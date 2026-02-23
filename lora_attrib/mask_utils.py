from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def load_mask(path: str | Path, size: Tuple[int, int]) -> np.ndarray:
    '''
    Load an image-space mask, convert to float32 in [0,1], and resize to `size` = (W,H).
    White = 1, black = 0. Any alpha channel is respected.
    '''
    im = Image.open(path).convert("RGBA")
    rgba = np.asarray(im).astype(np.float32) / 255.0
    rgb = rgba[..., :3]
    a = rgba[..., 3:4]
    # Luma + alpha as soft mask
    luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])
    m = (luma * a[..., 0]).clip(0.0, 1.0)

    if (im.size[0], im.size[1]) != size:
        im2 = Image.fromarray((m * 255).astype(np.uint8), mode="L").resize(size, resample=Image.BILINEAR)
        m = (np.asarray(im2).astype(np.float32) / 255.0).clip(0.0, 1.0)

    return m.astype(np.float32)
