"""Matplotlib visualization dashboards for vegetation, weed, water, and fertilizer analysis."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .pipeline import DetectionResult


def build_classification_rgb(result: DetectionResult) -> np.ndarray:
    """Create a categorical RGB map (Soil, Healthy Crop, Water Need, Fertilizer Need, Weed)."""
    h, w = result.crop_mask.shape
    canvas = np.full((h, w, 3), (68, 52, 42), dtype=np.uint8)
    canvas[result.health.healthy_crop_mask > 0] = (46, 204, 113)      # Green: Healthy Crop
    canvas[result.health.water_need_mask > 0] = (40, 195, 255)        # Cyan-Blue: Water Need
    canvas[result.health.fertilizer_need_mask > 0] = (245, 190, 35)   # Amber-Gold: Fertilizer Need
    canvas[result.weed_mask > 0] = (231, 76, 60)                      # Red: Weed
    return canvas


def _draw_zone_grid(ax, result: DetectionResult) -> None:
    """Render the original image with a 4x4 precision agriculture prescription grid."""
    from matplotlib.patches import Rectangle

    orig_rgb = cv2.cvtColor(result.original_bgr, cv2.COLOR_BGR2RGB)
    ax.imshow(orig_rgb)

    for zone in result.health.zones:
        action = zone.recommended_action
        if "Water" in action and "Fertilizer" in action:
            edge, tag = "#d946ef", "W+F"
        elif "Water" in action:
            edge, tag = "#38bdf8", "WATER"
        elif "Fertilizer" in action:
            edge, tag = "#fbbf24", "FERT"
        elif "Weed Control" in action:
            edge, tag = "#f87171", "WEED"
        else:
            edge, tag = "#4ade80", "OK"

        rect = Rectangle(
            (zone.x, zone.y),
            zone.width,
            zone.height,
            linewidth=1.3,
            edgecolor=edge,
            facecolor="none",
            alpha=0.85,
        )
        ax.add_patch(rect)
        ax.text(
            zone.x + 6,
            zone.y + 16,
            f"{zone.zone_id}: {tag}",
            color=edge,
            fontsize=7.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#0f172a", alpha=0.72, edgecolor="none"),
        )


def save_detection_dashboard(
    result: DetectionResult,
    output_path: str | Path,
    title: str = "Precision Agriculture: Weed, Water & Fertilizer Detection",
    show: bool = False,
) -> Path:
    """Render and save a 2x3 diagnostic dashboard using Matplotlib."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    orig_rgb = cv2.cvtColor(result.original_bgr, cv2.COLOR_BGR2RGB)
    annotated_rgb = cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB)
    class_rgb = build_classification_rgb(result)

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=130)
    fig.patch.set_facecolor("#111622")
    fig.suptitle(title, color="#f4f6fb", fontsize=14, fontweight="bold", y=0.97)

    # Panel 1: Original Field Imagery
    axes[0, 0].imshow(orig_rgb)
    axes[0, 0].set_title("1. Original Field Imagery", color="#dce3f0", fontsize=10.5)
    axes[0, 0].axis("off")

    # Panel 2: Excess Green (ExG) Index Heatmap
    exg_img = axes[0, 1].imshow(result.exg_map, cmap="YlGn", vmin=-0.3, vmax=0.9)
    axes[0, 1].set_title("2. Excess Green (ExG = 2g - r - b)", color="#dce3f0", fontsize=10.5)
    axes[0, 1].axis("off")
    cbar = fig.colorbar(exg_img, ax=axes[0, 1], fraction=0.046, pad=0.03)
    cbar.ax.yaxis.set_tick_params(color="#dce3f0", labelcolor="#dce3f0")

    # Panel 3: K-Means + Crop Health Map
    axes[0, 2].imshow(class_rgb)
    axes[0, 2].set_title("3. Crop Health & Weed Map", color="#dce3f0", fontsize=10.5)
    axes[0, 2].axis("off")
    legend_handles = [
        Patch(facecolor="#2ecc71", label=f"Healthy Crop ({result.metrics.healthy_crop_pct:.1f}%)"),
        Patch(facecolor="#28c3ff", label=f"Water Need ({result.metrics.water_need_pct:.1f}%)"),
        Patch(facecolor="#f5be23", label=f"Fertilizer Need ({result.metrics.fertilizer_need_pct:.1f}%)"),
        Patch(facecolor="#e74c3c", label=f"Weed ({result.metrics.weed_pct:.1f}%)"),
        Patch(facecolor="#44342a", label=f"Soil ({result.metrics.soil_pct:.1f}%)"),
    ]
    axes[0, 2].legend(
        handles=legend_handles,
        loc="lower left",
        facecolor="#182030",
        edgecolor="#32415c",
        labelcolor="#f4f6fb",
        fontsize=8,
    )

    # Panel 4: Water Need Stress Heatmap (Drought / Moisture Deficit)
    axes[1, 0].imshow(orig_rgb, alpha=0.35)
    water_im = axes[1, 0].imshow(
        np.ma.masked_where(result.crop_mask == 0, result.health.water_stress_map),
        cmap="Blues",
        vmin=0.1,
        vmax=0.9,
    )
    axes[1, 0].set_title(
        f"4. Water Need Zones ({result.metrics.water_patch_count} patches)",
        color="#7dd3fc",
        fontsize=10.5,
    )
    axes[1, 0].axis("off")
    fig.colorbar(water_im, ax=axes[1, 0], fraction=0.046, pad=0.03).ax.yaxis.set_tick_params(
        color="#dce3f0", labelcolor="#dce3f0"
    )

    # Panel 5: Fertilizer Need Stress Heatmap (Chlorosis / Nitrogen Deficiency)
    axes[1, 1].imshow(orig_rgb, alpha=0.35)
    fert_im = axes[1, 1].imshow(
        np.ma.masked_where(result.crop_mask == 0, result.health.fertilizer_stress_map),
        cmap="YlOrBr",
        vmin=0.1,
        vmax=0.9,
    )
    axes[1, 1].set_title(
        f"5. Fertilizer Need Zones ({result.metrics.fertilizer_patch_count} patches)",
        color="#fcd34d",
        fontsize=10.5,
    )
    axes[1, 1].axis("off")
    fig.colorbar(fert_im, ax=axes[1, 1], fraction=0.046, pad=0.03).ax.yaxis.set_tick_params(
        color="#dce3f0", labelcolor="#dce3f0"
    )

    # Panel 6: Localized Bounding Boxes & Actionable Zone Grid
    _draw_zone_grid(axes[1, 2], result)
    axes[1, 2].imshow(annotated_rgb, alpha=0.48)
    axes[1, 2].set_title("6. Action Prescription Grid & Patch Boxes", color="#dce3f0", fontsize=10.5)
    axes[1, 2].axis("off")

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(str(out), facecolor=fig.get_facecolor())

    if show:
        plt.show()
    else:
        plt.close(fig)

    return out


def save_lighting_comparison(
    scenarios: list[tuple[str, DetectionResult]],
    output_path: str | Path,
    show: bool = False,
) -> Path:
    """Save a multi-scenario comparison chart under variable ambient lighting."""
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cols = len(scenarios)
    fig, axes = plt.subplots(2, cols, figsize=(4.2 * cols, 7.2), dpi=130)
    fig.patch.set_facecolor("#111622")
    fig.suptitle(
        "Variable Ambient Field Lighting Robustness (ExG + K-Means + Crop Stress)",
        color="#f4f6fb",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    if cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for idx, (label, res) in enumerate(scenarios):
        orig_rgb = cv2.cvtColor(res.original_bgr, cv2.COLOR_BGR2RGB)
        ann_rgb = cv2.cvtColor(res.annotated_bgr, cv2.COLOR_BGR2RGB)

        axes[0, idx].imshow(orig_rgb)
        axes[0, idx].set_title(f"{label}\nInput", color="#dce3f0", fontsize=10)
        axes[0, idx].axis("off")

        axes[1, idx].imshow(ann_rgb)
        axes[1, idx].set_title(
            f"Crop: {res.metrics.crop_pct:.1f}% | Weed: {res.metrics.weed_pct:.1f}%\n"
            f"Water: {res.metrics.water_need_pct:.1f}% | Fert: {res.metrics.fertilizer_need_pct:.1f}%",
            color="#9ce8b9",
            fontsize=8.8,
        )
        axes[1, idx].axis("off")

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.subplots_adjust(hspace=0.28, wspace=0.08)
    fig.savefig(str(out), facecolor=fig.get_facecolor())

    if show:
        plt.show()
    else:
        plt.close(fig)

    return out
