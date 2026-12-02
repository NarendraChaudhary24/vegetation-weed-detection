"""Synthetic agricultural field imagery generator with variable lighting and crop stress."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SyntheticFieldSample:
    """Generated field image along with ground-truth crop, weed, water, and fertilizer masks."""

    image_bgr: np.ndarray
    gt_crop_mask: np.ndarray
    gt_healthy_crop_mask: np.ndarray
    gt_water_need_mask: np.ndarray
    gt_fertilizer_need_mask: np.ndarray
    gt_weed_mask: np.ndarray
    lighting: str


def _apply_ambient_lighting(image_bgr: np.ndarray, lighting: str) -> np.ndarray:
    """Simulate real-world outdoor illumination variations."""
    img = image_bgr.astype(np.float32)
    h, w, _ = img.shape

    if lighting == "normal":
        return np.clip(img, 0, 255).astype(np.uint8)

    if lighting == "harsh_shadow":
        yy, xx = np.mgrid[0:h, 0:w]
        shadow_edge = (0.65 * xx + 0.85 * yy) / (0.65 * w + 0.85 * h)
        attenuation = 1.0 - 0.55 / (1.0 + np.exp(-22.0 * (shadow_edge - 0.48)))
        img[:, :, 0] *= attenuation * 1.06
        img[:, :, 1] *= attenuation
        img[:, :, 2] *= attenuation * 0.96
        return np.clip(img, 0, 255).astype(np.uint8)

    if lighting == "overcast":
        img = img * 0.78 + np.array([22.0, 18.0, 12.0], dtype=np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    if lighting == "warm_sunset":
        grad = np.linspace(1.15, 0.82, w, dtype=np.float32)[None, :, None]
        img *= grad
        img[:, :, 0] *= 0.80
        img[:, :, 1] *= 1.00
        img[:, :, 2] *= 1.24
        return np.clip(img, 0, 255).astype(np.uint8)

    raise ValueError(f"Unknown lighting scenario: {lighting}")


def _sample_crop_leaf_color(rng: np.random.Generator, state: str) -> tuple[int, int, int]:
    """Return a BGR color for healthy, water-stressed, or fertilizer-deficient crop leaves."""
    if state == "water_need":
        # Dull, low-saturation gray-olive leaves (drought / wilting stress).
        return (
            int(rng.integers(72, 86)),
            int(rng.integers(116, 134)),
            int(rng.integers(76, 92)),
        )
    if state == "fertilizer_need":
        # Vivid yellow-green chlorotic leaves (nitrogen / chlorophyll deficiency).
        return (
            int(rng.integers(16, 28)),
            int(rng.integers(142, 162)),
            int(rng.integers(122, 142)),
        )
    # Healthy emerald green crop foliage.
    return (
        int(rng.integers(24, 42)),
        int(rng.integers(128, 162)),
        int(rng.integers(26, 46)),
    )


def generate_synthetic_field(
    width: int = 640,
    height: int = 480,
    lighting: str = "normal",
    seed: int = 42,
    include_stress: bool = True,
) -> SyntheticFieldSample:
    """Create a synthetic row-crop field with inter-row weeds and optional crop stress zones."""
    rng = np.random.default_rng(seed)

    soil_base = np.zeros((height, width, 3), dtype=np.float32)
    soil_base[:, :] = np.array([52.0, 74.0, 102.0], dtype=np.float32)
    soil_noise = rng.normal(0.0, 11.0, size=(height, width, 1)).astype(np.float32)
    speckle = rng.normal(0.0, 5.0, size=(height, width, 3)).astype(np.float32)
    canvas = np.clip(soil_base + soil_noise + speckle, 0, 255).astype(np.uint8)

    gt_healthy = np.zeros((height, width), dtype=np.uint8)
    gt_water = np.zeros((height, width), dtype=np.uint8)
    gt_fert = np.zeros((height, width), dtype=np.uint8)
    gt_weed = np.zeros((height, width), dtype=np.uint8)

    row_centers_y = np.linspace(int(height * 0.18), int(height * 0.84), 4, dtype=int)
    col_positions_x = list(range(45, width - 35, 58))

    for row_idx, row_y in enumerate(row_centers_y):
        for col_idx, cx in enumerate(col_positions_x):
            jitter_x = int(rng.integers(-6, 7))
            jitter_y = int(rng.integers(-6, 7))
            px, py = cx + jitter_x, int(row_y) + jitter_y

            state = "healthy"
            target_mask = gt_healthy
            if include_stress:
                if (row_idx == 0 and col_idx >= 6) or (row_idx == 2 and 1 <= col_idx <= 3):
                    state = "water_need"
                    target_mask = gt_water
                elif (row_idx == 1 and 3 <= col_idx <= 5) or (row_idx == 3 and col_idx >= 6):
                    state = "fertilizer_need"
                    target_mask = gt_fert

            for _ in range(7):
                lx = px + int(rng.integers(-16, 17))
                ly = py + int(rng.integers(-13, 14))
                rx = int(rng.integers(9, 16))
                ry = int(rng.integers(6, 11))
                angle = int(rng.integers(0, 180))
                color = _sample_crop_leaf_color(rng, state)
                cv2.ellipse(canvas, (lx, ly), (rx, ry), angle, 0, 360, color, -1)
                cv2.ellipse(target_mask, (lx, ly), (rx, ry), angle, 0, 360, 255, -1)

    weed_spots = [
        (int(width * 0.22), int(height * 0.30)),
        (int(width * 0.56), int(height * 0.29)),
        (int(width * 0.38), int(height * 0.52)),
        (int(width * 0.76), int(height * 0.51)),
        (int(width * 0.18), int(height * 0.73)),
        (int(width * 0.64), int(height * 0.74)),
    ]
    for wx, wy in weed_spots:
        for _ in range(5):
            lx = wx + int(rng.integers(-13, 14))
            ly = wy + int(rng.integers(-11, 12))
            radius = int(rng.integers(5, 10))
            color = (
                int(rng.integers(28, 46)),
                int(rng.integers(152, 184)),
                int(rng.integers(98, 126)),
            )
            cv2.circle(canvas, (lx, ly), radius, color, -1)
            cv2.circle(gt_weed, (lx, ly), radius, 255, -1)

    gt_crop = np.where((gt_healthy > 0) | (gt_water > 0) | (gt_fert > 0), 255, 0).astype(np.uint8)
    gt_water[gt_healthy > 0] = 0
    gt_fert[(gt_healthy > 0) | (gt_water > 0)] = 0
    gt_weed[gt_crop > 0] = 0

    sensor_noise = rng.normal(0.0, 4.0, size=(height, width, 3)).astype(np.float32)
    textured = np.clip(canvas.astype(np.float32) + sensor_noise, 0, 255).astype(np.uint8)
    lit_image = _apply_ambient_lighting(textured, lighting=lighting)

    return SyntheticFieldSample(
        image_bgr=lit_image,
        gt_crop_mask=gt_crop,
        gt_healthy_crop_mask=gt_healthy,
        gt_water_need_mask=gt_water,
        gt_fertilizer_need_mask=gt_fert,
        gt_weed_mask=gt_weed,
        lighting=lighting,
    )
