"""Vercel ASGI entrypoint (`app`) + CLI entry point for local VS Code runs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vegetation_detector import DetectionConfig, VegetationWeedDetector
from vegetation_detector.sample_generator import generate_synthetic_field
from web_app import app  # Top-level FastAPI ASGI app for Vercel Python runtime.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precision Agriculture: Weed, Water Need, and Fertilizer Need Detection."
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to an input field image (.jpg/.png). Uses synthetic demo imagery if omitted.",
    )
    parser.add_argument(
        "--lighting",
        type=str,
        default="harsh_shadow",
        choices=["normal", "harsh_shadow", "overcast", "warm_sunset"],
        help="Lighting condition for the generated demo field image.",
    )
    parser.add_argument(
        "--veg-method",
        type=str,
        default="otsu",
        choices=["otsu", "kmeans"],
        help="Method for ExG vegetation vs. soil segmentation.",
    )
    parser.add_argument(
        "--no-lighting-norm",
        action="store_true",
        help="Disable CLAHE ambient lighting normalization.",
    )
    parser.add_argument(
        "--lighting-benchmark",
        action="store_true",
        help="Run detection across all 4 ambient lighting conditions and save a comparison chart.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs"),
        help="Directory where output visualizations and sample images are saved.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display interactive Matplotlib window in addition to saving PNGs.",
    )
    return parser.parse_args()


def _print_summary(label: str, result) -> None:
    m = result.metrics
    print(f"\n=== Precision Agriculture Report: {label} ===")
    print(f"Image resolution     : {result.original_bgr.shape[1]}x{result.original_bgr.shape[0]}")
    print(f"Total Crop coverage  : {m.crop_pct:6.2f}% ({m.crop_pixels:,} px)")
    print(f"  - Healthy Crop     : {m.healthy_crop_pct:6.2f}% ({m.healthy_crop_pixels:,} px)")
    print(f"  - Water Need       : {m.water_need_pct:6.2f}% ({m.water_need_pixels:,} px) | {m.water_patch_count} patches")
    print(f"  - Fertilizer Need  : {m.fertilizer_need_pct:6.2f}% ({m.fertilizer_need_pixels:,} px) | {m.fertilizer_patch_count} patches")
    print(f"Weed coverage        : {m.weed_pct:6.2f}% ({m.weed_pixels:,} px) | {m.weed_patch_count} patches")
    print(f"Bare soil            : {m.soil_pct:6.2f}% ({m.soil_pixels:,} px)")

    if result.health.water_patches:
        print("Water-Needed Crop Locations (Irrigate):")
        for idx, p in enumerate(result.health.water_patches[:5], start=1):
            print(f"  Water{idx}: bbox=({p.x}, {p.y}, {p.width}x{p.height}), area={p.area_px} px")

    if result.health.fertilizer_patches:
        print("Fertilizer-Needed Crop Locations (Apply Nitrogen/Nutrients):")
        for idx, p in enumerate(result.health.fertilizer_patches[:5], start=1):
            print(f"  Fert{idx} : bbox=({p.x}, {p.y}, {p.width}x{p.height}), area={p.area_px} px")

    action_zones = [z for z in result.health.zones if z.recommended_action != "Healthy"]
    if action_zones:
        print("Zone Action Plan (4x4 Field Grid):")
        for z in action_zones:
            print(
                f"  Zone {z.zone_id}: {z.recommended_action:<28} "
                f"(Water={z.water_need_of_crop_pct:4.1f}% of crop, "
                f"Fert={z.fertilizer_need_of_crop_pct:4.1f}% of crop, "
                f"Weed={z.weed_pct:4.2f}%)"
            )


def main() -> int:
    # Lazy import so serverless deployments only need core dependencies.
    from vegetation_detector.visualization import (
        save_detection_dashboard,
        save_lighting_comparison,
    )

    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = DetectionConfig(
        normalize_lighting=not args.no_lighting_norm,
        veg_segmentation_method=args.veg_method,
    )
    detector = VegetationWeedDetector(config=config)

    if args.lighting_benchmark:
        scenarios = []
        for lighting in ("normal", "harsh_shadow", "overcast", "warm_sunset"):
            sample = generate_synthetic_field(lighting=lighting, include_stress=True)
            res = detector.analyze_image(sample.image_bgr)
            scenarios.append((lighting.replace("_", " ").title(), res))
            _print_summary(lighting, res)

        comp_path = save_lighting_comparison(
            scenarios,
            output_dir / "lighting_benchmark.png",
            show=args.show,
        )
        print(f"\nSaved lighting benchmark chart to: {comp_path}")
        return 0

    if args.image:
        image_path = Path(args.image)
        result = detector.analyze_file(image_path)
        stem = image_path.stem
        label = image_path.name
    else:
        sample = generate_synthetic_field(lighting=args.lighting, include_stress=True)
        sample_path = output_dir / f"sample_field_{args.lighting}.png"
        cv2.imwrite(str(sample_path), sample.image_bgr)
        result = detector.analyze_image(sample.image_bgr)
        stem = f"demo_{args.lighting}"
        label = f"synthetic ({args.lighting})"
        print(f"Generated sample field image at: {sample_path}")

    _print_summary(label, result)
    dashboard_path = save_detection_dashboard(
        result,
        output_dir / f"{stem}_dashboard.png",
        title=f"Vegetation, Weed, Water & Fertilizer Detection - {label}",
        show=args.show,
    )
    overlay_path = output_dir / f"{stem}_overlay.png"
    cv2.imwrite(str(overlay_path), result.annotated_bgr)

    print(f"Saved diagnostic dashboard to: {dashboard_path}")
    print(f"Saved annotated overlay to   : {overlay_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
