from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler


@dataclass
class SensitivityResult:
    image: Image.Image
    heatmap: np.ndarray
    heatmap_latent: np.ndarray
    mask_score: Optional[float]
    meta: Dict


def _get_add_time_ids(pipe, height, width, batch, device, dtype):
    original_size = (height, width)
    target_size = (height, width)
    crops_coords_top_left = (0, 0)

    sig = inspect.signature(pipe._get_add_time_ids)
    kwargs = {}
    if "text_encoder_projection_dim" in sig.parameters:
        kwargs["text_encoder_projection_dim"] = getattr(
            pipe.text_encoder_2.config, "projection_dim", None
        )

    add_time_ids = pipe._get_add_time_ids(
        original_size,
        crops_coords_top_left,
        target_size,
        dtype=dtype,
        **kwargs,
    )

    add_time_ids = add_time_ids.to(device)
    add_time_ids = add_time_ids.repeat(batch, 1)
    return add_time_ids


@torch.no_grad()
def generate_with_lora_sensitivity(
    prompt: str,
    negative_prompt: str,
    lora_path: str | Path,
    *,
    model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    height: int = 1024,
    width: int = 1024,
    num_inference_steps: int = 30,
    guidance_scale: float = 6.0,
    seed: int = 0,
    lora_scale_on: float = 1.0,
    lora_scale_off: float = 0.0,
    late_steps: int = 0,
    mask: Optional[np.ndarray] = None,
) -> SensitivityResult:

    assert height % 8 == 0 and width % 8 == 0

    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
        use_safetensors=True,
    ).to(device)

    # ---- VAE must be float32 to avoid NaNs ----
    pipe.vae.to(dtype=torch.float32)

    # ---- Load LoRA ----
    pipe.load_lora_weights(str(lora_path))
    adapter_names = pipe.get_active_adapters()
    print("Loaded adapters:", adapter_names)
    adapter_name = adapter_names[0]

    # Explicitly activate adapter
    pipe.set_adapters([adapter_name], adapter_weights=[lora_scale_on])

    # ---- Two independent schedulers ----
    sched_on = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    sched_off = EulerDiscreteScheduler.from_config(pipe.scheduler.config)

    sched_on.set_timesteps(num_inference_steps, device=device)
    sched_off.set_timesteps(num_inference_steps, device=device)

    timesteps = sched_on.timesteps

    do_cfg = guidance_scale > 1.0

    prompt_embeds, neg_embeds, pooled, neg_pooled = pipe.encode_prompt(
        prompt=prompt,
        prompt_2=None,
        device=torch.device(device),
        num_images_per_prompt=1,
        do_classifier_free_guidance=do_cfg,
        negative_prompt=negative_prompt,
        negative_prompt_2=None,
    )

    if do_cfg:
        prompt_embeds = torch.cat([neg_embeds, prompt_embeds], dim=0)
        add_text_embeds = torch.cat([neg_pooled, pooled], dim=0)
        batch = 2
    else:
        add_text_embeds = pooled
        batch = 1

    add_time_ids = _get_add_time_ids(
        pipe, height, width, batch, device, prompt_embeds.dtype
    )

    generator = torch.Generator(device=device).manual_seed(seed)

    latents = torch.randn(
        (1, pipe.unet.config.in_channels, height // 8, width // 8),
        generator=generator,
        device=device,
        dtype=dtype,
    )

    if hasattr(sched_on, "init_noise_sigma"):
        latents = latents * sched_on.init_noise_sigma

    acc = torch.zeros((height // 8, width // 8), device=device)

    if late_steps > 0:
        start_i = max(0, len(timesteps) - late_steps)
    else:
        start_i = 0

    for i, t in enumerate(tqdm(timesteps, desc="Denoising (with sensitivity)")):

        lat_in = latents

        if do_cfg:
            latent_input = torch.cat([lat_in] * 2)
        else:
            latent_input = lat_in

        # ---- ON branch ----
        pipe.set_adapters([adapter_name], adapter_weights=[lora_scale_on])
        latent_on = sched_on.scale_model_input(latent_input.clone(), t)

        noise_on = pipe.unet(
            latent_on,
            t,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs={"text_embeds": add_text_embeds, "time_ids": add_time_ids},
            return_dict=True,
        ).sample

        if do_cfg:
            noise_uncond, noise_text = noise_on.chunk(2)
            noise_on = noise_uncond + guidance_scale * (
                noise_text - noise_uncond
            )

        lat_prev_on = sched_on.step(
            noise_on, t, lat_in, return_dict=True
        ).prev_sample

        # ---- OFF branch ----
        pipe.set_adapters([adapter_name], adapter_weights=[lora_scale_off])
        latent_off = sched_off.scale_model_input(latent_input.clone(), t)

        noise_off = pipe.unet(
            latent_off,
            t,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs={"text_embeds": add_text_embeds, "time_ids": add_time_ids},
            return_dict=True,
        ).sample

        if do_cfg:
            noise_uncond, noise_text = noise_off.chunk(2)
            noise_off = noise_uncond + guidance_scale * (
                noise_text - noise_uncond
            )

        lat_prev_off = sched_off.step(
            noise_off, t, lat_in, return_dict=True
        ).prev_sample

        # ---- Accumulate sensitivity ----
        if i >= start_i:
            delta = (lat_prev_on - lat_prev_off).float()
            acc += torch.linalg.vector_norm(delta[0], dim=0)

        # Continue trajectory with LoRA ON
        latents = lat_prev_on

    # Safety check
    if not torch.isfinite(latents).all():
        raise RuntimeError("Latents contain NaN/Inf before decode.")

    # ---- Decode ----
    scaling_factor = pipe.vae.config.scaling_factor
    latents_decode = (latents / scaling_factor).to(torch.float32)

    image = pipe.vae.decode(latents_decode, return_dict=True).sample
    image = (image / 2 + 0.5).clamp(0, 1)

    image_np = image[0].cpu().permute(1, 2, 0).numpy()
    image_pil = pipe.image_processor.numpy_to_pil(image_np[None])[0]

    # ---- Heatmap normalization ----
    acc_np = acc.cpu().numpy()
    acc_log = np.log1p(acc_np)
    acc_lat = (acc_log - acc_log.min()) / (
        acc_log.max() - acc_log.min() + 1e-12
    )

    acc_t = torch.from_numpy(acc_lat)[None, None]
    acc_up = F.interpolate(
        acc_t, size=(height, width), mode="bilinear", align_corners=False
    )[0, 0].numpy()

    mask_score = None
    if mask is not None:
        mask_score = float((mask * acc_up).sum() / (mask.sum() + 1e-12))

    return SensitivityResult(
        image=image_pil,
        heatmap=acc_up,
        heatmap_latent=acc_lat,
        mask_score=mask_score,
        meta=dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            lora_path=str(lora_path),
            steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        ),
    )