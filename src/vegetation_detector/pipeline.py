"""End-to-end Vegetation, Weed, Water Need & Fertilizer Need Detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .clustering import WeedPatch, cluster_crop_and_weed, segment_vegetation
from .crop_health import CropHealthResult, StressPatch, analyze_crop_health
from .indices import compute_excess_green
from .preprocessing import apply_lighting_normalization, smooth_image


@dataclass(frozen=True)
class DetectionConfig:
    """Configuration options for ExG + K-Means vegetation, weed, and crop-health detection."""

    normalize_lighting: bool = True
    clahe_clip_limit: float = 2.0
    gaussian_kernel: int = 5
    veg_segmentation_method: str = "otsu"
    min_exg_floor: float = 0.05
    veg_morph_kernel: int = 5
    cluster_morph_kernel: int = 3
    kmeans_attempts: int = 10
    crop_selection: str = "auto"
    min_weed_area: int = 60
    water_stress_threshold: float = 0.52
    fertilizer_stress_threshold: float = 0.48
    min_stress_patch_area: int = 50
    grid_rows: int = 4
    grid_cols: int = 4


@dataclass(frozen=True)
class CoverageMetrics:
    """Quantitative pixel and percentage breakdown of the analyzed field."""

    total_pixels: int
    soil_pixels: int
    crop_pixels: int
    weed_pixels: int
    vegetation_pixels: int
    healthy_crop_pixels: int
    water_need_pixels: int
    fertilizer_need_pixels: int
    soil_pct: float
    crop_pct: float
    weed_pct: float
    healthy_crop_pct: float
    water_need_pct: float
    fertilizer_need_pct: float
    weed_share_of_vegetation_pct: float
    weed_patch_count: int
    water_patch_count: int
    fertilizer_patch_count: int


@dataclass
class DetectionResult:
    """Container holding all intermediate maps, masks, overlays, health analysis, and metrics."""

    original_bgr: np.ndarray
    preprocessed_bgr: np.ndarray
    exg_map: np.ndarray
    vegetation_mask: np.ndarray
    crop_mask: np.ndarray
    weed_mask: np.ndarray
    soil_mask: np.ndarray
    health: CropHealthResult
    overlay_bgr: np.ndarray
    annotated_bgr: np.ndarray
    weed_patches: list[WeedPatch]
    metrics: CoverageMetrics


class VegetationWeedDetector:
    """Precision agriculture detector combining ExG, K-Means, and crop stress indices."""

    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()

    def analyze_image(self, image_bgr: np.ndarray) -> DetectionResult:
        """Run preprocessing, ExG extraction, K-Means clustering, and crop-need analysis."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Cannot analyze an empty image.")

        working = image_bgr.copy()
        if self.config.normalize_lighting:
            working = apply_lighting_normalization(
                working,
                clip_limit=self.config.clahe_clip_limit,
            )

        smoothed = smooth_image(working, kernel_size=self.config.gaussian_kernel)
        exg_map = compute_excess_green(smoothed)

        vegetation_mask = segment_vegetation(
            exg_map=exg_map,
            method=self.config.veg_segmentation_method,
            min_exg_floor=self.config.min_exg_floor,
            morph_kernel=self.config.veg_morph_kernel,
            kmeans_attempts=self.config.kmeans_attempts,
        )

        crop_mask, weed_mask, weed_patches = cluster_crop_and_weed(
            image_bgr=smoothed,
            exg_map=exg_map,
            vegetation_mask=vegetation_mask,
            kmeans_attempts=self.config.kmeans_attempts,
            crop_selection=self.config.crop_selection,
            min_weed_area=self.config.min_weed_area,
            morph_kernel=self.config.cluster_morph_kernel,
        )

        health = analyze_crop_health(
            image_bgr=smoothed,
            exg_map=exg_map,
            crop_mask=crop_mask,
            weed_mask=weed_mask,
            water_threshold=self.config.water_stress_threshold,
            fertilizer_threshold=self.config.fertilizer_stress_threshold,
            min_patch_area=self.config.min_stress_patch_area,
            grid_rows=self.config.grid_rows,
            grid_cols=self.config.grid_cols,
        )

        soil_mask = np.where((crop_mask == 0) & (weed_mask == 0), 255, 0).astype(np.uint8)
        overlay_bgr = self._build_segmentation_overlay(image_bgr, health, weed_mask)
        annotated_bgr = self._draw_localized_boxes(
            overlay_bgr,
            weed_patches=weed_patches,
            water_patches=health.water_patches,
            fertilizer_patches=health.fertilizer_patches,
        )
        metrics = self._compute_metrics(crop_mask, weed_mask, soil_mask, weed_patches, health)

        return DetectionResult(
            original_bgr=image_bgr,
            preprocessed_bgr=smoothed,
            exg_map=exg_map,
            vegetation_mask=vegetation_mask,
            crop_mask=crop_mask,
            weed_mask=weed_mask,
            soil_mask=soil_mask,
            health=health,
            overlay_bgr=overlay_bgr,
            annotated_bgr=annotated_bgr,
            weed_patches=weed_patches,
            metrics=metrics,
        )

    def analyze_file(self, image_path: str | Path) -> DetectionResult:
        """Load an image file from disk and run detection."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"OpenCV failed to decode image: {path}")
        return self.analyze_image(image_bgr)

    @staticmethod
    def _build_segmentation_overlay(
        image_bgr: np.ndarray,
        health: CropHealthResult,
        weed_mask: np.ndarray,
    ) -> np.ndarray:
        """Blend Healthy Crop (green), Water Need (cyan), Fertilizer Need (amber), and Weed (red)."""
        blended = image_bgr.astype(np.float32)
        healthy_sel = health.healthy_crop_mask > 0
        water_sel = health.water_need_mask > 0
        fert_sel = health.fertilizer_need_mask > 0
        weed_sel = weed_mask > 0

        blended[healthy_sel] = 0.55 * blended[healthy_sel] + 0.45 * np.array([60.0, 210.0, 90.0])
        blended[water_sel] = 0.30 * blended[water_sel] + 0.70 * np.array([245.0, 190.0, 35.0])     # BGR cyan-blue
        blended[fert_sel] = 0.30 * blended[fert_sel] + 0.70 * np.array([35.0, 195.0, 250.0])      # BGR amber-gold
        blended[weed_sel] = 0.35 * blended[weed_sel] + 0.65 * np.array([45.0, 45.0, 245.0])       # BGR red
        return np.clip(blended, 0, 255).astype(np.uint8)

    @staticmethod
    def _draw_localized_boxes(
        overlay_bgr: np.ndarray,
        weed_patches: list[WeedPatch],
        water_patches: list[StressPatch],
        fertilizer_patches: list[StressPatch],
    ) -> np.ndarray:
        """Annotate Weed (yellow), Water Need (cyan), and Fertilizer Need (orange) regions."""
        annotated = overlay_bgr.copy()

        for idx, patch in enumerate(weed_patches, start=1):
            cv2.rectangle(
                annotated,
                (patch.x, patch.y),
                (patch.x + patch.width, patch.y + patch.height),
                (60, 76, 255),
                2,
            )
            cv2.putText(
                annotated,
                f"Weed{idx}",
                (patch.x, max(14, patch.y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (120, 140, 255),
                1,
                cv2.LINE_AA,
            )

        for idx, patch in enumerate(water_patches, start=1):
            cv2.rectangle(
                annotated,
                (patch.x, patch.y),
                (patch.x + patch.width, patch.y + patch.height),
                (255, 220, 40),
                2,
            )
            cv2.putText(
                annotated,
                f"Water{idx}",
                (patch.x, max(14, patch.y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 235, 90),
                1,
                cv2.LINE_AA,
            )

        for idx, patch in enumerate(fertilizer_patches, start=1):
            cv2.rectangle(
                annotated,
                (patch.x, patch.y),
                (patch.x + patch.width, patch.y + patch.height),
                (30, 175, 255),
                2,
            )
            cv2.putText(
                annotated,
                f"Fert{idx}",
                (patch.x, max(14, patch.y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (70, 210, 255),
                1,
                cv2.LINE_AA,
            )

        return annotated

    @staticmethod
    def _compute_metrics(
        crop_mask: np.ndarray,
        weed_mask: np.ndarray,
        soil_mask: np.ndarray,
        weed_patches: list[WeedPatch],
        health: CropHealthResult,
    ) -> CoverageMetrics:
        total = int(crop_mask.size)
        crop_px = int(np.count_nonzero(crop_mask))
        weed_px = int(np.count_nonzero(weed_mask))
        soil_px = int(np.count_nonzero(soil_mask))
        veg_px = crop_px + weed_px

        return CoverageMetrics(
            total_pixels=total,
            soil_pixels=soil_px,
            crop_pixels=crop_px,
            weed_pixels=weed_px,
            vegetation_pixels=veg_px,
            healthy_crop_pixels=health.healthy_crop_pixels,
            water_need_pixels=health.water_need_pixels,
            fertilizer_need_pixels=health.fertilizer_need_pixels,
            soil_pct=round(100.0 * soil_px / total, 2),
            crop_pct=round(100.0 * crop_px / total, 2),
            weed_pct=round(100.0 * weed_px / total, 2),
            healthy_crop_pct=health.healthy_crop_pct,
            water_need_pct=health.water_need_pct,
            fertilizer_need_pct=health.fertilizer_need_pct,
            weed_share_of_vegetation_pct=round(100.0 * weed_px / veg_px, 2) if veg_px > 0 else 0.0,
            weed_patch_count=len(weed_patches),
            water_patch_count=len(health.water_patches),
            fertilizer_patch_count=len(health.fertilizer_patches),
        )
