"""Shared masked square ROI with explicit pixel-center mapping."""

import numpy as np
from PIL import Image


def masked_roi(rgb, mask, size, normalize=False):
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("Empty foreground mask")
    side = int(np.ceil(1.1 * max(np.ptp(x) + 1, np.ptp(y) + 1)))
    left = (int(x.min()) + int(x.max()) + 1 - side) // 2
    top = (int(y.min()) + int(y.max()) + 1 - side) // 2
    rgb = np.asarray(rgb).copy()
    if normalize:
        foreground = rgb[mask].astype(np.float32)
        luminance = foreground @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        low, high = np.percentile(luminance, [2, 98])
        if high > low:
            rgb[mask] = np.clip((foreground - low) * (255 / (high - low)), 0, 255).astype(np.uint8)
    rgb[~mask] = 0
    image = Image.fromarray(rgb).crop((left, top, left + side, top + side))
    return np.asarray(image.resize((size, size), Image.Resampling.BILINEAR)), np.array([left, top]), side


def from_roi(points, origin, side, size):
    return (points + 0.5) * (side / size) + origin - 0.5
