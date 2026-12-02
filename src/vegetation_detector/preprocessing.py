"""Preprocessing utilities for illumination normalization and noise reduction."""

from __future__ import annotations

import cv2
import numpy as np


def apply_lighting_normalization(
    image_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Normalize uneven ambient field lighting using CLAHE on the L* channel.

    Converting to CIE LAB isolates luminance (L*) from chrominance (a*, b*),
    so local contrast enhancement balances shadows and bright highlights
    without distorting green vs. soil color ratios.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty.")

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_normalized = clahe.apply(l_channel)

    merged_lab = cv2.merge((l_normalized, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def smooth_image(image_bgr: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply Gaussian smoothing to suppress soil and leaf micro-texture noise."""
    if kernel_size <= 1:
        return image_bgr.copy()
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image_bgr, (kernel_size, kernel_size), sigmaX=0)


def compute_normalized_rgb(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute illumination-invariant chromaticity coordinates (r, g, b).

    Each channel is normalized by total pixel intensity (R + G + B) so that
    multiplicative lighting changes (clouds, shadows, sun angle) cancel out.
    """
    bgr_float = image_bgr.astype(np.float32) / 255.0
    b_ch, g_ch, r_ch = cv2.split(bgr_float)

    total = r_ch + g_ch + b_ch
    safe_total = np.where(total > 1e-6, total, 1.0)

    r_norm = np.where(total > 1e-6, r_ch / safe_total, 0.0)
    g_norm = np.where(total > 1e-6, g_ch / safe_total, 0.0)
    b_norm = np.where(total > 1e-6, b_ch / safe_total, 0.0)
    return r_norm, g_norm, b_norm
