"""Unsupervised segmentation and K-Means clustering for crop vs. weed separation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .indices import compute_excess_red, normalize_index_to_uint8
from .preprocessing import compute_normalized_rgb


@dataclass(frozen=True)
class WeedPatch:
    """Connected-component metadata for a detected weed cluster."""

    x: int
    y: int
    width: int
    height: int
    area_px: int
    centroid: tuple[float, float]


def refine_binary_mask(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Remove isolated noise speckles and fill small canopy gaps."""
    if kernel_size <= 1:
        return (mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return (closed > 0).astype(np.uint8) * 255


def segment_vegetation(
    exg_map: np.ndarray,
    method: str = "otsu",
    min_exg_floor: float = 0.05,
    morph_kernel: int = 5,
    kmeans_attempts: int = 5,
) -> np.ndarray:
    """Separate total vegetation from bare soil/background using ExG."""
    if method not in {"otsu", "kmeans"}:
        raise ValueError(f"Unsupported vegetation segmentation method: {method}")

    if method == "otsu":
        exg_u8 = normalize_index_to_uint8(exg_map)
        _, otsu_mask = cv2.threshold(exg_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        veg_bool = (otsu_mask > 0) & (exg_map > min_exg_floor)
    else:
        samples = exg_map.reshape(-1, 1).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
        _, labels, centers = cv2.kmeans(
            samples,
            2,
            None,
            criteria,
            kmeans_attempts,
            cv2.KMEANS_PP_CENTERS,
        )
        veg_cluster = int(np.argmax(centers[:, 0]))
        label_map = labels.reshape(exg_map.shape)
        veg_bool = (label_map == veg_cluster) & (exg_map > min_exg_floor)

    raw_mask = veg_bool.astype(np.uint8) * 255
    return refine_binary_mask(raw_mask, kernel_size=morph_kernel)


def _compute_plant_area_map(vegetation_mask: np.ndarray) -> np.ndarray:
    """Map each vegetation pixel to the area of its connected plant canopy."""
    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bridged = cv2.dilate(vegetation_mask, bridge_kernel, iterations=1)
    _, comp_map, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float32)
    areas[0] = 0.0
    return areas[comp_map]


def _build_vegetation_features(
    image_bgr: np.ndarray,
    exg_map: np.ndarray,
    veg_coords: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Build illumination-invariant spectral features for K-Means clustering."""
    exr_map = compute_excess_red(image_bgr)
    exgr_map = exg_map - exr_map
    r_norm, g_norm, b_norm = compute_normalized_rgb(image_bgr)

    ngrdi = (g_norm - r_norm) / np.maximum(g_norm + r_norm, 1e-5)
    gb_diff = (g_norm - b_norm) / np.maximum(g_norm + b_norm, 1e-5)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    ys, xs = veg_coords
    features = np.column_stack(
        [
            exg_map[ys, xs],
            exgr_map[ys, xs],
            ngrdi[ys, xs],
            gb_diff[ys, xs],
            hsv[ys, xs, 0],  # Hue angle (brightness-invariant)
        ]
    ).astype(np.float32)

    means = np.mean(features, axis=0, keepdims=True)
    stds = np.std(features, axis=0, keepdims=True)
    return (features - means) / np.where(stds > 1e-5, stds, 1.0)


def _select_crop_cluster(
    veg_coords: tuple[np.ndarray, np.ndarray],
    labels: np.ndarray,
    exg_map: np.ndarray,
    plant_area_map: np.ndarray,
    strategy: str = "auto",
) -> int:
    """Identify which of the 2 K-Means clusters corresponds to Crop vs. Weed."""
    ys, xs = veg_coords
    stats: dict[int, dict[str, float]] = {}

    for cid in (0, 1):
        sel = labels == cid
        if not np.any(sel):
            stats[cid] = {"exg": -1.0, "area": 0.0, "count": 0.0}
            continue
        stats[cid] = {
            "exg": float(np.mean(exg_map[ys[sel], xs[sel]])),
            "area": float(np.median(plant_area_map[ys[sel], xs[sel]])),
            "count": float(np.sum(sel)),
        }

    if strategy == "higher_exg":
        return 0 if stats[0]["exg"] >= stats[1]["exg"] else 1
    if strategy == "larger_area":
        return 0 if stats[0]["area"] >= stats[1]["area"] else 1

    score_0 = 0.0
    score_1 = 0.0
    for key, weight in (("exg", 0.55), ("area", 0.45)):
        if stats[0][key] > stats[1][key]:
            score_0 += weight
        elif stats[1][key] > stats[0][key]:
            score_1 += weight

    if abs(score_0 - score_1) < 1e-6:
        return 0 if stats[0]["count"] >= stats[1]["count"] else 1
    return 0 if score_0 > score_1 else 1


def _rescue_stressed_crop_canopies(
    crop_mask: np.ndarray,
    weed_mask: np.ndarray,
    vegetation_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reassign crop-scale connected canopies from weed_mask back to crop_mask.

    Stressed crops (water/fertilizer deficient) have lower ExG than healthy crops,
    so K=2 spectral K-Means groups them with off-green weeds. However, full crop
    plants retain crop-scale canopy area whereas inter-row weeds remain smaller.
    """
    num_crop, _, crop_stats, _ = cv2.connectedComponentsWithStats(crop_mask, connectivity=8)
    if num_crop <= 1:
        return crop_mask, weed_mask

    crop_areas = crop_stats[1:, cv2.CC_STAT_AREA]
    valid_crop_areas = crop_areas[crop_areas >= 80]
    if valid_crop_areas.size == 0:
        return crop_mask, weed_mask

    median_crop_area = float(np.median(valid_crop_areas))
    min_stressed_crop_area = 0.65 * median_crop_area

    num_weed, weed_comp, weed_stats, _ = cv2.connectedComponentsWithStats(weed_mask, connectivity=8)
    updated_crop = crop_mask.copy()
    updated_weed = np.zeros_like(weed_mask)

    for label_id in range(1, num_weed):
        area = int(weed_stats[label_id, cv2.CC_STAT_AREA])
        comp_sel = weed_comp == label_id
        # Also check the underlying vegetation canopy scale in case a crop plant had minor edge clipping.
        if area >= min_stressed_crop_area:
            updated_crop[comp_sel] = 255
        else:
            updated_weed[comp_sel] = 255

    return updated_crop, updated_weed


def extract_weed_patches(weed_mask: np.ndarray, min_patch_area: int = 60) -> tuple[np.ndarray, list[WeedPatch]]:
    """Filter small noise components and return bounding boxes for weed regions."""
    num_labels, comp_map, stats, centroids = cv2.connectedComponentsWithStats(weed_mask, connectivity=8)
    filtered_mask = np.zeros_like(weed_mask)
    patches: list[WeedPatch] = []

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_patch_area:
            continue
        filtered_mask[comp_map == label_id] = 255
        patches.append(
            WeedPatch(
                x=int(stats[label_id, cv2.CC_STAT_LEFT]),
                y=int(stats[label_id, cv2.CC_STAT_TOP]),
                width=int(stats[label_id, cv2.CC_STAT_WIDTH]),
                height=int(stats[label_id, cv2.CC_STAT_HEIGHT]),
                area_px=area,
                centroid=(float(centroids[label_id, 0]), float(centroids[label_id, 1])),
            )
        )

    patches.sort(key=lambda p: p.area_px, reverse=True)
    return filtered_mask, patches


def cluster_crop_and_weed(
    image_bgr: np.ndarray,
    exg_map: np.ndarray,
    vegetation_mask: np.ndarray,
    kmeans_attempts: int = 10,
    crop_selection: str = "auto",
    min_weed_area: int = 60,
    morph_kernel: int = 3,
) -> tuple[np.ndarray, np.ndarray, list[WeedPatch]]:
    """Apply K-Means clustering on vegetation pixels to distinguish crops from weeds."""
    veg_coords = np.where(vegetation_mask > 0)
    veg_count = len(veg_coords[0])
    shape = exg_map.shape

    if veg_count < 20:
        empty = np.zeros(shape, dtype=np.uint8)
        return vegetation_mask.copy(), empty, []

    plant_area_map = _compute_plant_area_map(vegetation_mask)
    features = _build_vegetation_features(image_bgr, exg_map, veg_coords)

    if float(np.max(np.std(features, axis=0))) < 1e-4:
        empty = np.zeros(shape, dtype=np.uint8)
        return vegetation_mask.copy(), empty, []

    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    _, raw_labels, _ = cv2.kmeans(
        features,
        2,
        None,
        criteria,
        kmeans_attempts,
        cv2.KMEANS_PP_CENTERS,
    )
    labels = raw_labels.ravel()

    crop_cid = _select_crop_cluster(
        veg_coords=veg_coords,
        labels=labels,
        exg_map=exg_map,
        plant_area_map=plant_area_map,
        strategy=crop_selection,
    )

    ys, xs = veg_coords
    crop_mask = np.zeros(shape, dtype=np.uint8)
    weed_mask = np.zeros(shape, dtype=np.uint8)

    is_crop = labels == crop_cid
    crop_mask[ys[is_crop], xs[is_crop]] = 255
    weed_mask[ys[~is_crop], xs[~is_crop]] = 255

    crop_mask = refine_binary_mask(crop_mask, kernel_size=morph_kernel)
    weed_mask = refine_binary_mask(weed_mask, kernel_size=morph_kernel)
    weed_mask[crop_mask > 0] = 0

    if crop_selection == "auto":
        crop_mask, weed_mask = _rescue_stressed_crop_canopies(crop_mask, weed_mask, vegetation_mask)

    weed_mask, weed_patches = extract_weed_patches(weed_mask, min_patch_area=min_weed_area)

    return crop_mask, weed_mask, weed_patches
