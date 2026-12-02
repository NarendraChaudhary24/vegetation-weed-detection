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


def compute_stress_indices(image_bgr: np.ndarray, exg_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute illumination-invariant Water Stress and Fertilizer Stress score maps in [0, 1].

    - Fertilizer Stress (Nitrogen / Chlorophyll Deficiency -> Chlorosis):
      Healthy chlorophyll strongly absorbs red and reflects green (high NGRDI).
      Chlorotic leaves turn yellowish-green: NGRDI = (g - r)/(g + r) drops while
      yellow chroma (r + g - 2*b) and HSV saturation remain high.

    - Water Stress (Drought / Moisture Deficit -> Wilting & Desiccation):
      Dehydrated leaves lose turgor and pigment vibrancy, turning dull gray-olive
      with lower HSV saturation, elevated normalized blue/red relative to green,
      and reduced Excess Green (ExG).
    """
    r_norm, g_norm, b_norm = compute_normalized_rgb(image_bgr)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_norm = hsv[:, :, 1] / 255.0
    hue = hsv[:, :, 0]  # OpenCV Hue in [0, 179]

    ngrdi = (g_norm - r_norm) / np.maximum(g_norm + r_norm, 1e-5)
    yellow_chroma = np.clip((r_norm + g_norm - 2.0 * b_norm), 0.0, 1.0)

    # Fertilizer need: yellowing shift (hue < 44 or low NGRDI) with vivid saturation.
    low_ngrdi = np.clip((0.40 - ngrdi) / 0.40, 0.0, 1.0)
    yellow_hue_shift = np.clip((48.0 - hue) / 22.0, 0.0, 1.0)
    sat_gate = np.clip((sat_norm - 0.48) / 0.25, 0.0, 1.0)
    fertilizer_score = np.clip(
        (0.50 * low_ngrdi + 0.30 * yellow_chroma + 0.20 * yellow_hue_shift) * sat_gate,
        0.0,
        1.0,
    ).astype(np.float32)

    # Water need: dull, low-saturation leaves with reduced ExG and higher blue/red ratio.
    low_sat = np.clip((0.62 - sat_norm) / 0.32, 0.0, 1.0)
    low_exg = np.clip((0.72 - exg_map) / 0.50, 0.0, 1.0)
    blue_shift = np.clip((b_norm - 0.14) / 0.18, 0.0, 1.0)
    water_score = np.clip(
        0.50 * low_sat + 0.30 * low_exg + 0.20 * blue_shift,
        0.0,
        1.0,
    ).astype(np.float32)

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
    water_score, fert_score = compute_stress_indices(image_bgr, exg_map)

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

    # Guarantee mutually exclusive masks inside crop canopy.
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
