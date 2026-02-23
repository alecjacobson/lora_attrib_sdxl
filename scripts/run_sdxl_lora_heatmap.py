#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
from PIL import Image

from lora_attrib import generate_with_lora_sensitivity
from lora_attrib.mask_utils import load_mask
from lora_attrib.viz import heatmap_to_rgba, blend_overlay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True, type=str)
    ap.add_argument("--negative", default="", type=str)
    ap.add_argument("--lora_path", required=True, type=str)

    ap.add_argument("--model_id", default="stabilityai/stable-diffusion-xl-base-1.0", type=str)
    ap.add_argument("--height", default=1024, type=int)
    ap.add_argument("--width", default=1024, type=int)
    ap.add_argument("--steps", default=30, type=int)
    ap.add_argument("--guidance", default=6.0, type=float)
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument("--late_steps", default=0, type=int, help="Accumulate only over last K steps (0=all).")

    ap.add_argument("--mask_path", default=None, type=str, help="Optional image-space mask (white=1).")
    ap.add_argument("--outdir", default="outputs/run", type=str)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    mask = None
    if args.mask_path:
        mask = load_mask(args.mask_path, size=(args.width, args.height))

    res = generate_with_lora_sensitivity(
        prompt=args.prompt,
        negative_prompt=args.negative,
        lora_path=args.lora_path,
        model_id=args.model_id,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        seed=args.seed,
        late_steps=args.late_steps,
        mask=mask,
    )

    res.image.save(outdir / "final.png")

    heat_rgba = heatmap_to_rgba(res.heatmap, cmap="inferno")
    Image.fromarray(heat_rgba, mode="RGBA").save(outdir / "heatmap.png")

    overlay = blend_overlay(res.image, heat_rgba, alpha=0.45)
    overlay.save(outdir / "overlay.png")

    np.save(outdir / "heatmap.npy", res.heatmap.astype(np.float32))

    with open(outdir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(res.meta, f, indent=2)

    if res.mask_score is not None:
        print(f"mask_score: {res.mask_score:.6f}")
    print(f"wrote: {outdir}")


if __name__ == "__main__":
    main()
