"""Unit and integration tests for ExG + K-Means weed, water, and fertilizer detection."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vegetation_detector import DetectionConfig, VegetationWeedDetector
from vegetation_detector.indices import compute_excess_green
from vegetation_detector.sample_generator import generate_synthetic_field
from vegetation_detector.visualization import save_detection_dashboard


def _mask_iou(pred: np.ndarray, target: np.ndarray) -> float:
    p = pred > 0
    t = target > 0
    union = np.count_nonzero(p | t)
    if union == 0:
        return 1.0
    return float(np.count_nonzero(p & t) / union)


def test_exg_highlights_green_over_soil() -> None:
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    img[:, :20] = (50, 75, 105)   # Brown soil (BGR)
    img[:, 20:] = (30, 155, 35)   # Green vegetation (BGR)

    exg = compute_excess_green(img)
    assert float(np.mean(exg[:, 20:])) > 0.35
    assert float(np.mean(exg[:, :20])) < 0.05


def test_exg_illumination_invariance_under_shadow() -> None:
    bright_leaf = np.full((20, 20, 3), (40, 160, 40), dtype=np.uint8)
    shadow_leaf = np.full((20, 20, 3), (20, 80, 20), dtype=np.uint8)

    exg_bright = compute_excess_green(bright_leaf)
    exg_shadow = compute_excess_green(shadow_leaf)
    assert np.allclose(exg_bright, exg_shadow, atol=1e-2)


@pytest.mark.parametrize("lighting", ["normal", "harsh_shadow", "overcast", "warm_sunset"])
def test_crop_and_weed_separation_under_variable_lighting(lighting: str) -> None:
    sample = generate_synthetic_field(lighting=lighting, seed=42, include_stress=False)
    detector = VegetationWeedDetector(DetectionConfig(veg_segmentation_method="otsu"))
    result = detector.analyze_image(sample.image_bgr)

    gt_veg = (sample.gt_crop_mask > 0) | (sample.gt_weed_mask > 0)
    veg_iou = _mask_iou(result.vegetation_mask, gt_veg.astype(np.uint8) * 255)
    crop_iou = _mask_iou(result.crop_mask, sample.gt_crop_mask)
    weed_iou = _mask_iou(result.weed_mask, sample.gt_weed_mask)

    assert veg_iou > 0.85, f"Low vegetation IoU ({veg_iou:.3f}) under {lighting}"
    assert crop_iou > 0.80, f"Low crop IoU ({crop_iou:.3f}) under {lighting}"
    assert weed_iou > 0.65, f"Low weed IoU ({weed_iou:.3f}) under {lighting}"
    assert result.metrics.weed_patch_count >= 4
    assert result.metrics.water_need_pixels == 0
    assert result.metrics.fertilizer_need_pixels == 0


@pytest.mark.parametrize("lighting", ["normal", "harsh_shadow", "overcast", "warm_sunset"])
def test_water_and_fertilizer_need_detection(lighting: str) -> None:
    sample = generate_synthetic_field(lighting=lighting, seed=42, include_stress=True)
    detector = VegetationWeedDetector(DetectionConfig(veg_segmentation_method="otsu"))
    result = detector.analyze_image(sample.image_bgr)

    water_iou = _mask_iou(result.health.water_need_mask, sample.gt_water_need_mask)
    fert_iou = _mask_iou(result.health.fertilizer_need_mask, sample.gt_fertilizer_need_mask)

    assert water_iou > 0.60, f"Low water-need IoU ({water_iou:.3f}) under {lighting}"
    assert fert_iou > 0.60, f"Low fertilizer-need IoU ({fert_iou:.3f}) under {lighting}"
    assert result.metrics.water_patch_count >= 2
    assert result.metrics.fertilizer_patch_count >= 2
    assert any("Water" in z.recommended_action for z in result.health.zones)
    assert any("Fertilizer" in z.recommended_action for z in result.health.zones)


def test_kmeans_vegetation_segmentation_mode() -> None:
    sample = generate_synthetic_field(lighting="normal", seed=7, include_stress=False)
    detector = VegetationWeedDetector(DetectionConfig(veg_segmentation_method="kmeans"))
    result = detector.analyze_image(sample.image_bgr)

    assert result.metrics.crop_pixels > result.metrics.weed_pixels > 0
    assert result.metrics.soil_pixels > 0


def test_pure_soil_image_produces_minimal_false_positives() -> None:
    rng = np.random.default_rng(123)
    soil = np.full((120, 120, 3), (55, 78, 108), dtype=np.float32)
    soil += rng.normal(0.0, 6.0, size=soil.shape)
    soil_u8 = np.clip(soil, 0, 255).astype(np.uint8)

    detector = VegetationWeedDetector()
    result = detector.analyze_image(soil_u8)
    assert result.metrics.vegetation_pixels == 0
    assert result.metrics.weed_patch_count == 0
    assert result.metrics.water_patch_count == 0
    assert result.metrics.fertilizer_patch_count == 0


def test_dashboard_export_creates_png(tmp_path: Path) -> None:
    sample = generate_synthetic_field(lighting="harsh_shadow", seed=99, include_stress=True)
    detector = VegetationWeedDetector()
    result = detector.analyze_image(sample.image_bgr)

    out_png = tmp_path / "dashboard.png"
    saved = save_detection_dashboard(result, out_png, show=False)
    assert saved.is_file()
    assert saved.stat().st_size > 10_000
