from __future__ import annotations

import numpy as np
from PIL import Image
import matplotlib.cm as cm


def normalize01(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32)
    lo = float(np.min(x))
    hi = float(np.max(x))
    if hi - lo < eps:
        return np.zeros_like(x, dtype=np.float32)
    return (x - lo) / (hi - lo)


def heatmap_to_rgba(h01: np.ndarray, cmap: str = "inferno") -> np.ndarray:
    '''
    h01: HxW in [0,1]
    returns HxWx4 uint8 RGBA
    '''
    m = cm.get_cmap(cmap)
    rgba = (m(h01) * 255.0).astype(np.uint8)
    return rgba


def blend_overlay(image: Image.Image, heat_rgba: np.ndarray, alpha: float = 0.45) -> Image.Image:
    '''
    Blend heatmap onto an RGB image.
    '''
    base = image.convert("RGBA")
    heat = Image.fromarray(heat_rgba, mode="RGBA")
    # Use heat's alpha channel scaled by alpha
    heat_arr = np.asarray(heat).astype(np.float32)
    heat_arr[..., 3] = (heat_arr[..., 3] * alpha).clip(0, 255)
    heat = Image.fromarray(heat_arr.astype(np.uint8), mode="RGBA")
    out = Image.alpha_composite(base, heat)
    return out.convert("RGB")
