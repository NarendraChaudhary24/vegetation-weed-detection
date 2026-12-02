"""Color transformation vegetation indices for field imagery analysis."""

from __future__ import annotations

import numpy as np

from .preprocessing import compute_normalized_rgb


def compute_excess_green(image_bgr: np.ndarray) -> np.ndarray:
    """Calculate the Excess Green (ExG) index: ExG = 2*g - r - b.

    Uses chromaticity-normalized (r, g, b) coordinates (Woebbecke et al., 1995)
    to emphasize green plant reflectance while suppressing bare soil and shadows.
    Values typically lie in [-1.0, 2.0].
    """
    r_norm, g_norm, b_norm = compute_normalized_rgb(image_bgr)
    return (2.0 * g_norm - r_norm - b_norm).astype(np.float32)


def compute_excess_red(image_bgr: np.ndarray) -> np.ndarray:
    """Calculate the Excess Red (ExR) index: ExR = 1.4*r - g."""
    r_norm, g_norm, _ = compute_normalized_rgb(image_bgr)
    return (1.4 * r_norm - g_norm).astype(np.float32)


def compute_exgr(image_bgr: np.ndarray) -> np.ndarray:
    """Calculate ExGR = ExG - ExR for sharper soil-vegetation separation."""
    return (compute_excess_green(image_bgr) - compute_excess_red(image_bgr)).astype(np.float32)


def normalize_index_to_uint8(index_map: np.ndarray) -> np.ndarray:
    """Linearly rescale a floating-point vegetation index map to [0, 255] uint8."""
    min_val = float(np.min(index_map))
    max_val = float(np.max(index_map))
    if max_val - min_val < 1e-6:
        return np.zeros(index_map.shape, dtype=np.uint8)
    scaled = (index_map - min_val) / (max_val - min_val) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)
