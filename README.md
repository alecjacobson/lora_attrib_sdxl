# SDXL LoRA Sensitivity Heatmap (same-latent denoiser delta)

This project generates an SDXL image **with** a LoRA, and simultaneously computes a
**per-pixel heatmap** estimating *where* that LoRA affected the sampling trajectory.

Core idea:
1) Run the sampler with LoRA **on** (this is the image you show the user), producing latents x_t.
2) At each step, at the *same* x_t, evaluate the denoiser twice:
   - LoRA scale = 1
   - LoRA scale = 0
3) Convert both predictions into the next latent via the scheduler, and accumulate
   ||x_{t-1}^{lora} - x_{t-1}^{base}|| per latent pixel.
4) Upsample the latent heatmap to image resolution.

This gives you:
- `final.png` : the generated image (LoRA on)
- `heatmap.png` : the sensitivity heatmap
- `overlay.png` : heatmap blended on top of the image
- optionally a scalar score for any user mask M.

> Note: setting LoRA scale=0 relies on how diffusers applies LoRA.
> Diffusers documents that adapter scaling via `set_adapters` scales the attention weights,
> and does not affect other parts. If your LoRA modifies non-attention modules, "scale=0"
> might not perfectly recover the pure base model. See the caveat in the diffusers docs:
> https://huggingface.co/docs/diffusers/main/en/using-diffusers/loading_adapters#lora

## Setup

Recommended: Python 3.10+ and a CUDA GPU with enough VRAM for SDXL.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### SDXL base weights

By default we use the Hugging Face model id:
- `stabilityai/stable-diffusion-xl-base-1.0`

If you need a HF token, export it (or login with `huggingface-cli login`):

```bash
export HUGGINGFACE_TOKEN=...
```

## Get the LoRA file

This repo expects you to provide a local path to a LoRA `.safetensors` file.

Civitai usually provides direct downloads of the form:

```bash
wget "https://civitai.com/api/download/models/<DOWNLOAD_ID>" -O my_lora.safetensors
```

This pattern is shown in the diffusers docs (Civitai download + `load_lora_weights`):
https://huggingface.co/docs/diffusers/main/en/using-diffusers/loading_adapters#lora

For the “3D glasses SDXL” LoRA you linked, grab its download id from the site, download it,
and pass the resulting file path to the script.

## Run

Example (make a portrait and let the LoRA add glasses):

```bash
python scripts/run_sdxl_lora_heatmap.py \
  --prompt "photo portrait of a smiling person, studio lighting, 85mm lens" \
  --negative "blurry, low quality" \
  --lora_path /path/to/3d_glasses.safetensors \
  --height 1024 --width 1024 \
  --steps 30 --guidance 6.0 \
  --seed 123 \
  --outdir outputs/glasses
```

If you have a user mask (white=1, black=0) in image space:

```bash
python scripts/run_sdxl_lora_heatmap.py \
  ... \
  --mask_path /path/to/mask.png
```

It prints a `mask_score` in `[0, 1]` (higher = LoRA influence concentrated in the mask).

## Tips

- If the heatmap looks too global, try:
  - increasing `--late_steps` (e.g. 10) to emphasize the last K denoising steps
  - reducing `--guidance`
  - using more steps
- If you want interactive brushing after generation:
  - keep `heatmap.npy` around
  - score any brush mask M by `sum(M*H)/sum(M)` (with H the upsampled heatmap).
