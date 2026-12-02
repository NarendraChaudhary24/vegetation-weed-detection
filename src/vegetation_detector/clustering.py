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
    """Separate total vegetation from bare soil/background using ExG.

    Args:
        exg_map: Floating-point Excess Green index map.
        method: ``"otsu"`` or ``"kmeans"``.
        min_exg_floor: Physical lower bound on ExG to prevent classifying
            pure-soil images as vegetation.
        morph_kernel: Elliptical kernel size for morphological cleanup.
        kmeans_attempts: Number of random restarts when ``method="kmeans"``.

    Returns:
        Binary uint8 mask (255 = vegetation, 0 = soil/background).
    """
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


def _build_vegetation_features(
    image_bgr: np.ndarray,
    exg_map: np.ndarray,
    vegetation_mask: np.ndarray,
    veg_coords: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Build illumination-invariant chromaticity + structural canopy features.

    All spectral features rely on channel ratios or hue angle so shadow
    attenuation cancels out, while log connected-component canopy area helps
    keep stressed crop leaves within row canopies separated from isolated weeds.
    """
    exr_map = compute_excess_red(image_bgr)
    exgr_map = exg_map - exr_map
    r_norm, g_norm, b_norm = compute_normalized_rgb(image_bgr)

    ngrdi = (g_norm - r_norm) / np.maximum(g_norm + r_norm, 1e-5)
    gb_diff = (g_norm - b_norm) / np.maximum(g_norm + b_norm, 1e-5)

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    # Lighting-invariant structural scale per connected plant canopy cluster.
    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bridged = cv2.dilate(vegetation_mask, bridge_kernel, iterations=1)
    _, comp_map, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float32)
    areas[0] = 0.0
    log_area_map = np.log1p(areas[comp_map])

    ys, xs = veg_coords
    features = np.column_stack(
        [
            exg_map[ys, xs],
            exgr_map[ys, xs],
            ngrdi[ys, xs],
            gb_diff[ys, xs],
            hsv[ys, xs, 0],  # Hue angle (brightness-invariant)
            log_area_map[ys, xs],
        ]
    ).astype(np.float32)

    means = np.mean(features, axis=0, keepdims=True)
    stds = np.std(features, axis=0, keepdims=True)
    return (features - means) / np.where(stds > 1e-5, stds, 1.0)


def _median_component_area(binary_mask: np.ndarray) -> float:
    """Compute median connected-component area for a binary cluster mask."""
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    valid = areas[areas >= 10]
    if valid.size == 0:
        return float(np.median(areas))
    return float(np.median(valid))


def _select_crop_cluster(
    shape: tuple[int, int],
    veg_coords: tuple[np.ndarray, np.ndarray],
    labels: np.ndarray,
    exg_map: np.ndarray,
    lab_a: np.ndarray,
    strategy: str = "auto",
) -> int:
    """Identify which K-Means cluster corresponds to crop vs. weed vegetation."""
    ys, xs = veg_coords
    cluster_stats: dict[int, dict[str, float]] = {}

    for cid in (0, 1):
        sel = labels == cid
        if not np.any(sel):
            cluster_stats[cid] = {"exg": -1.0, "green_a": -255.0, "area": 0.0, "count": 0.0}
            continue

        c_mask = np.zeros(shape, dtype=np.uint8)
        c_mask[ys[sel], xs[sel]] = 255
        cluster_stats[cid] = {
            "exg": float(np.mean(exg_map[ys[sel], xs[sel]])),
            "green_a": float(-np.mean(lab_a[ys[sel], xs[sel]])),
            "area": _median_component_area(c_mask),
            "count": float(np.sum(sel)),
        }

    if strategy == "higher_exg":
        return 0 if cluster_stats[0]["exg"] >= cluster_stats[1]["exg"] else 1
    if strategy == "larger_area":
        return 0 if cluster_stats[0]["area"] >= cluster_stats[1]["area"] else 1

    # Auto strategy: combine relative ExG intensity, LAB green purity, and canopy patch scale.
    score_0 = 0.0
    score_1 = 0.0
    for key, weight in (("exg", 0.45), ("green_a", 0.25), ("area", 0.30)):
        v0, v1 = cluster_stats[0][key], cluster_stats[1][key]
        span = abs(v0 - v1)
        if span > 1e-6:
            if v0 > v1:
                score_0 += weight
            else:
                score_1 += weight

    if abs(score_0 - score_1) < 1e-6:
        return 0 if cluster_stats[0]["count"] >= cluster_stats[1]["count"] else 1
    return 0 if score_0 > score_1 else 1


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
    """Apply K-Means clustering on vegetation pixels to distinguish crops from weeds.

    Returns:
        Tuple of ``(crop_mask, weed_mask, weed_patches)`` where masks are uint8 (0 or 255).
    """
    veg_coords = np.where(vegetation_mask > 0)
    veg_count = len(veg_coords[0])
    shape = exg_map.shape

    if veg_count < 20:
        empty = np.zeros(shape, dtype=np.uint8)
        return vegetation_mask.copy(), empty, []

    features = _build_vegetation_features(image_bgr, exg_map, vegetation_mask, veg_coords)

    # Guard against uniform synthetic/monoculture vegetation with zero variance.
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

    lab_a = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[:, :, 1].astype(np.float32)
    crop_cid = _select_crop_cluster(
        shape=shape,
        veg_coords=veg_coords,
        labels=labels,
        exg_map=exg_map,
        lab_a=lab_a,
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

    # Ensure mutually exclusive masks after morphological closing.
    weed_mask[crop_mask > 0] = 0
    weed_mask, weed_patches = extract_weed_patches(weed_mask, min_patch_area=min_weed_area)

    return crop_mask, weed_mask, weed_patches
