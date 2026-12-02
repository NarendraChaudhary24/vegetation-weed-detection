"""Crop health analysis for Water Need (drought stress) and Fertilizer Need (chlorosis)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .preprocessing import compute_normalized_rgb


@dataclass(frozen=True)
class StressPatch:
    """Connected-component metadata for a crop stress region."""

    need_type: str  # "water" or "fertilizer"
    x: int
    y: int
    width: int
    height: int
    area_px: int
    centroid: tuple[float, float]


@dataclass(frozen=True)
class FieldZoneReport:
    """Grid-cell prescription summary for targeted irrigation, fertilization, and weeding."""

    zone_id: str
    row: int
    col: int
    x: int
    y: int
    width: int
    height: int
    crop_pct: float
    weed_pct: float
    water_need_of_crop_pct: float
    fertilizer_need_of_crop_pct: float
    recommended_action: str


@dataclass
class CropHealthResult:
    """Masks, stress score maps, localized patches, and zone prescriptions."""

    healthy_crop_mask: np.ndarray
    water_need_mask: np.ndarray
    fertilizer_need_mask: np.ndarray
    water_stress_map: np.ndarray
    fertilizer_stress_map: np.ndarray
    water_patches: list[StressPatch]
    fertilizer_patches: list[StressPatch]
    zones: list[FieldZoneReport]
    healthy_crop_pixels: int
    water_need_pixels: int
    fertilizer_need_pixels: int
    healthy_crop_pct: float
    water_need_pct: float
    fertilizer_need_pct: float


def compute_stress_indices(
    image_bgr: np.ndarray,
    exg_map: np.ndarray,
    crop_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute canopy-relative, illumination-invariant Water and Fertilizer stress maps in [0, 1].

    Each crop pixel is scored relative to the field's healthy crop baseline
    (75th percentile of ExG, Saturation, and NGRDI within ``crop_mask``).
    Comparing against the field's own canopy baseline cancels uniform shifts
    caused by overcast haze, cloud shadows, or golden-hour sunset casts.
    """
    r_norm, g_norm, b_norm = compute_normalized_rgb(image_bgr)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_norm = hsv[:, :, 1] / 255.0

    ngrdi = (g_norm - r_norm) / np.maximum(g_norm + r_norm, 1e-5)
    yellow_chroma = np.clip(r_norm + g_norm - 2.0 * b_norm, 0.0, 1.0)

    if crop_mask is not None and np.count_nonzero(crop_mask) >= 20:
        crop_sel = crop_mask > 0
        sat_ref = max(float(np.percentile(sat_norm[crop_sel], 75)), 0.25)
        exg_ref = max(float(np.percentile(exg_map[crop_sel], 75)), 0.20)
        ngrdi_ref = max(float(np.percentile(ngrdi[crop_sel], 75)), 0.12)
    else:
        sat_ref, exg_ref, ngrdi_ref = 0.60, 0.55, 0.32

    # Fertilizer Need (Chlorosis / Nitrogen Deficiency):
    # Relative drop in NGRDI + strong yellow chroma while leaf saturation remains high.
    ngrdi_drop = np.clip((ngrdi_ref - ngrdi) / 0.26, 0.0, 1.0)
    sat_ratio = np.clip(sat_norm / sat_ref, 0.0, 1.5)
    vivid_gate = np.clip((sat_ratio - 0.72) / 0.22, 0.0, 1.0)
    yellow_signal = np.clip((yellow_chroma - 0.35) / 0.35, 0.0, 1.0)
    fertilizer_score = np.clip(
        (0.70 * ngrdi_drop + 0.30 * yellow_signal) * vivid_gate,
        0.0,
        1.0,
    ).astype(np.float32)

    # Water Need (Drought / Wilting Stress):
    # Sharp relative drop in BOTH saturation and ExG compared to healthy canopy.
    sat_drop = np.clip((0.84 - sat_ratio) / 0.34, 0.0, 1.0)
    exg_ratio = np.clip(exg_map / exg_ref, 0.0, 1.5)
    exg_drop = np.clip((0.82 - exg_ratio) / 0.36, 0.0, 1.0)
    water_score = np.clip(0.60 * sat_drop + 0.40 * exg_drop, 0.0, 1.0).astype(np.float32)

    return water_score, fertilizer_score


def _extract_stress_patches(
    mask: np.ndarray,
    need_type: str,
    min_patch_area: int = 50,
) -> tuple[np.ndarray, list[StressPatch]]:
    """Filter tiny noise specks and extract bounding boxes for stress regions."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    num_labels, comp_map, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    filtered = np.zeros_like(mask)
    patches: list[StressPatch] = []

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_patch_area:
            continue
        filtered[comp_map == label_id] = 255
        patches.append(
            StressPatch(
                need_type=need_type,
                x=int(stats[label_id, cv2.CC_STAT_LEFT]),
                y=int(stats[label_id, cv2.CC_STAT_TOP]),
                width=int(stats[label_id, cv2.CC_STAT_WIDTH]),
                height=int(stats[label_id, cv2.CC_STAT_HEIGHT]),
                area_px=area,
                centroid=(float(centroids[label_id, 0]), float(centroids[label_id, 1])),
            )
        )

    patches.sort(key=lambda p: p.area_px, reverse=True)
    return filtered, patches


def _build_zone_grid(
    crop_mask: np.ndarray,
    weed_mask: np.ndarray,
    water_mask: np.ndarray,
    fertilizer_mask: np.ndarray,
    grid_rows: int = 4,
    grid_cols: int = 4,
) -> list[FieldZoneReport]:
    """Divide the field into management zones and recommend targeted actions."""
    h, w = crop_mask.shape
    row_edges = np.linspace(0, h, grid_rows + 1, dtype=int)
    col_edges = np.linspace(0, w, grid_cols + 1, dtype=int)
    zones: list[FieldZoneReport] = []

    for r in range(grid_rows):
        for c in range(grid_cols):
            y0, y1 = int(row_edges[r]), int(row_edges[r + 1])
            x0, x1 = int(col_edges[c]), int(col_edges[c + 1])
            zone_area = max(1, (y1 - y0) * (x1 - x0))

            c_px = int(np.count_nonzero(crop_mask[y0:y1, x0:x1]))
            w_px = int(np.count_nonzero(weed_mask[y0:y1, x0:x1]))
            wat_px = int(np.count_nonzero(water_mask[y0:y1, x0:x1]))
            fert_px = int(np.count_nonzero(fertilizer_mask[y0:y1, x0:x1]))

            wat_of_crop = (100.0 * wat_px / c_px) if c_px > 0 else 0.0
            fert_of_crop = (100.0 * fert_px / c_px) if c_px > 0 else 0.0
            weed_pct = 100.0 * w_px / zone_area

            actions: list[str] = []
            if wat_of_crop >= 12.0:
                actions.append("Water")
            if fert_of_crop >= 12.0:
                actions.append("Fertilizer")
            if weed_pct >= 1.2:
                actions.append("Weed Control")

            zones.append(
                FieldZoneReport(
                    zone_id=f"R{r + 1}C{c + 1}",
                    row=r,
                    col=c,
                    x=x0,
                    y=y0,
                    width=x1 - x0,
                    height=y1 - y0,
                    crop_pct=round(100.0 * c_px / zone_area, 2),
                    weed_pct=round(weed_pct, 2),
                    water_need_of_crop_pct=round(wat_of_crop, 2),
                    fertilizer_need_of_crop_pct=round(fert_of_crop, 2),
                    recommended_action=" + ".join(actions) if actions else "Healthy",
                )
            )

    return zones


def analyze_crop_health(
    image_bgr: np.ndarray,
    exg_map: np.ndarray,
    crop_mask: np.ndarray,
    weed_mask: np.ndarray,
    water_threshold: float = 0.52,
    fertilizer_threshold: float = 0.48,
    min_patch_area: int = 50,
    grid_rows: int = 4,
    grid_cols: int = 4,
) -> CropHealthResult:
    """Classify detected crop canopy into Healthy, Water Need, and Fertilizer Need."""
    water_score, fert_score = compute_stress_indices(image_bgr, exg_map, crop_mask=crop_mask)

    crop_bool = crop_mask > 0
    raw_water = crop_bool & (water_score >= water_threshold) & (water_score >= fert_score)
    raw_fert = crop_bool & (fert_score >= fertilizer_threshold) & (fert_score > water_score)

    water_mask, water_patches = _extract_stress_patches(
        raw_water.astype(np.uint8) * 255,
        need_type="water",
        min_patch_area=min_patch_area,
    )
    fertilizer_mask, fertilizer_patches = _extract_stress_patches(
        raw_fert.astype(np.uint8) * 255,
        need_type="fertilizer",
        min_patch_area=min_patch_area,
    )

    fertilizer_mask[water_mask > 0] = 0
    healthy_mask = np.where(crop_bool & (water_mask == 0) & (fertilizer_mask == 0), 255, 0).astype(np.uint8)

    total_px = int(crop_mask.size)
    healthy_px = int(np.count_nonzero(healthy_mask))
    water_px = int(np.count_nonzero(water_mask))
    fert_px = int(np.count_nonzero(fertilizer_mask))

    zones = _build_zone_grid(
        crop_mask=crop_mask,
        weed_mask=weed_mask,
        water_mask=water_mask,
        fertilizer_mask=fertilizer_mask,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
    )

    return CropHealthResult(
        healthy_crop_mask=healthy_mask,
        water_need_mask=water_mask,
        fertilizer_need_mask=fertilizer_mask,
        water_stress_map=water_score * crop_bool.astype(np.float32),
        fertilizer_stress_map=fert_score * crop_bool.astype(np.float32),
        water_patches=water_patches,
        fertilizer_patches=fertilizer_patches,
        zones=zones,
        healthy_crop_pixels=healthy_px,
        water_need_pixels=water_px,
        fertilizer_need_pixels=fert_px,
        healthy_crop_pct=round(100.0 * healthy_px / total_px, 2),
        water_need_pct=round(100.0 * water_px / total_px, 2),
        fertilizer_need_pct=round(100.0 * fert_px / total_px, 2),
    )
