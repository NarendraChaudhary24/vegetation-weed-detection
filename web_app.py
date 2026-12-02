"""FastAPI application and local launcher for Vercel & VS Code client demos."""

from __future__ import annotations

import argparse
import base64
from pathlib import Path
import sys
import threading
from typing import Any
import webbrowser

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
WEB_DIR = PROJECT_ROOT / "web"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vegetation_detector import DetectionConfig, VegetationWeedDetector
from vegetation_detector.sample_generator import generate_synthetic_field
from vegetation_detector.visualization import build_classification_rgb

# Pure-NumPy colormap stops (RGB) so Vercel does not need matplotlib installed.
_COLORMAP_STOPS: dict[str, np.ndarray] = {
    "YlGn": np.array(
        [
            [255, 255, 229],
            [217, 240, 163],
            [120, 198, 121],
            [35, 132, 67],
            [0, 69, 41],
        ],
        dtype=np.float32,
    ),
    "Blues": np.array(
        [
            [247, 251, 255],
            [198, 219, 239],
            [107, 174, 214],
            [33, 113, 181],
            [8, 48, 107],
        ],
        dtype=np.float32,
    ),
    "YlOrBr": np.array(
        [
            [255, 255, 229],
            [254, 227, 145],
            [254, 153, 41],
            [204, 76, 2],
            [102, 37, 6],
        ],
        dtype=np.float32,
    ),
}


def _apply_lut_colormap(normed: np.ndarray, cmap_name: str) -> np.ndarray:
    """Map a [0, 1] scalar array into a BGR image using linear color stops."""
    stops = _COLORMAP_STOPS[cmap_name]
    positions = np.linspace(0.0, 1.0, len(stops))
    flat = np.clip(normed.ravel(), 0.0, 1.0)
    r = np.interp(flat, positions, stops[:, 0])
    g = np.interp(flat, positions, stops[:, 1])
    b = np.interp(flat, positions, stops[:, 2])
    bgr = np.stack([b, g, r], axis=-1).reshape(*normed.shape, 3)
    return np.clip(bgr, 0, 255).astype(np.uint8)


def _encode_png_data_url(image_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("Failed to encode PNG image.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _encode_heatmap_data_url(
    scalar_map: np.ndarray,
    cmap_name: str,
    vmin: float,
    vmax: float,
    mask: np.ndarray | None = None,
    underlay_bgr: np.ndarray | None = None,
) -> str:
    normed = np.clip((scalar_map - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    bgr = _apply_lut_colormap(normed, cmap_name)

    if mask is not None and underlay_bgr is not None:
        dim_bg = (underlay_bgr.astype(np.float32) * 0.40).astype(np.uint8)
        sel = mask > 0
        out = dim_bg.copy()
        out[sel] = bgr[sel]
        return _encode_png_data_url(out)

    return _encode_png_data_url(bgr)


def _render_zone_grid_bgr(result) -> np.ndarray:
    canvas = cv2.addWeighted(result.original_bgr, 0.52, result.overlay_bgr, 0.48, 0)
    for zone in result.health.zones:
        action = zone.recommended_action
        if "Water" in action and "Fertilizer" in action:
            color, tag = (239, 70, 217), "W+F"
        elif "Water" in action:
            color, tag = (248, 189, 56), "WATER"
        elif "Fertilizer" in action:
            color, tag = (36, 191, 251), "FERT"
        elif "Weed Control" in action:
            color, tag = (113, 113, 248), "WEED"
        else:
            color, tag = (128, 222, 74), "OK"

        p1 = (zone.x, zone.y)
        p2 = (zone.x + zone.width - 1, zone.y + zone.height - 1)
        cv2.rectangle(canvas, p1, p2, color, 2)
        cv2.rectangle(canvas, (zone.x + 2, zone.y + 2), (zone.x + 112, zone.y + 22), (15, 23, 42), -1)
        cv2.putText(
            canvas,
            f"{zone.zone_id}: {tag}",
            (zone.x + 6, zone.y + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def run_analysis_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute detection from JSON request payload and return base64 images + metrics."""
    lighting = payload.get("lighting", "harsh_shadow")
    include_stress = bool(payload.get("include_stress", True))
    normalize_lighting = bool(payload.get("normalize_lighting", True))
    veg_method = payload.get("veg_method", "otsu")
    if veg_method not in {"otsu", "kmeans"}:
        veg_method = "otsu"

    config = DetectionConfig(
        normalize_lighting=normalize_lighting,
        veg_segmentation_method=veg_method,
    )
    detector = VegetationWeedDetector(config=config)

    image_data_url = payload.get("image_data_url")
    if image_data_url:
        if "," in image_data_url:
            _, b64_part = image_data_url.split(",", 1)
        else:
            b64_part = image_data_url
        raw_bytes = base64.b64decode(b64_part)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError("Could not decode uploaded image file.")
        h, w = image_bgr.shape[:2]
        if max(h, w) > 1280:
            scale = 1280.0 / max(h, w)
            image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        source_label = payload.get("filename") or "Uploaded Field Image"
    else:
        if lighting not in {"normal", "harsh_shadow", "overcast", "warm_sunset"}:
            lighting = "harsh_shadow"
        sample = generate_synthetic_field(lighting=lighting, include_stress=include_stress)
        image_bgr = sample.image_bgr
        source_label = f"Demo Field ({lighting.replace('_', ' ').title()})"

    result = detector.analyze_image(image_bgr)
    class_bgr = cv2.cvtColor(build_classification_rgb(result), cv2.COLOR_RGB2BGR)
    zone_grid_bgr = _render_zone_grid_bgr(result)

    m = result.metrics
    return {
        "source_label": source_label,
        "resolution": f"{result.original_bgr.shape[1]} × {result.original_bgr.shape[0]}",
        "metrics": {
            "total_pixels": m.total_pixels,
            "crop_pct": m.crop_pct,
            "healthy_crop_pct": m.healthy_crop_pct,
            "water_need_pct": m.water_need_pct,
            "fertilizer_need_pct": m.fertilizer_need_pct,
            "weed_pct": m.weed_pct,
            "soil_pct": m.soil_pct,
            "crop_pixels": m.crop_pixels,
            "healthy_crop_pixels": m.healthy_crop_pixels,
            "water_need_pixels": m.water_need_pixels,
            "fertilizer_need_pixels": m.fertilizer_need_pixels,
            "weed_pixels": m.weed_pixels,
            "soil_pixels": m.soil_pixels,
            "weed_patch_count": m.weed_patch_count,
            "water_patch_count": m.water_patch_count,
            "fertilizer_patch_count": m.fertilizer_patch_count,
        },
        "images": {
            "original": _encode_png_data_url(result.original_bgr),
            "annotated": _encode_png_data_url(result.annotated_bgr),
            "zone_grid": _encode_png_data_url(zone_grid_bgr),
            "classification": _encode_png_data_url(class_bgr),
            "exg": _encode_heatmap_data_url(result.exg_map, "YlGn", -0.3, 0.9),
            "water_stress": _encode_heatmap_data_url(
                result.health.water_stress_map,
                "Blues",
                0.1,
                0.9,
                mask=result.crop_mask,
                underlay_bgr=result.original_bgr,
            ),
            "fertilizer_stress": _encode_heatmap_data_url(
                result.health.fertilizer_stress_map,
                "YlOrBr",
                0.1,
                0.9,
                mask=result.crop_mask,
                underlay_bgr=result.original_bgr,
            ),
        },
        "zones": [
            {
                "zone_id": z.zone_id,
                "row": z.row,
                "col": z.col,
                "crop_pct": z.crop_pct,
                "weed_pct": z.weed_pct,
                "water_need_of_crop_pct": z.water_need_of_crop_pct,
                "fertilizer_need_of_crop_pct": z.fertilizer_need_of_crop_pct,
                "recommended_action": z.recommended_action,
            }
            for z in result.health.zones
        ],
        "patches": {
            "water": [
                {"id": f"Water{i}", "x": p.x, "y": p.y, "w": p.width, "h": p.height, "area_px": p.area_px}
                for i, p in enumerate(result.health.water_patches[:10], start=1)
            ],
            "fertilizer": [
                {"id": f"Fert{i}", "x": p.x, "y": p.y, "w": p.width, "h": p.height, "area_px": p.area_px}
                for i, p in enumerate(result.health.fertilizer_patches[:10], start=1)
            ],
            "weed": [
                {"id": f"Weed{i}", "x": p.x, "y": p.y, "w": p.width, "h": p.height, "area_px": p.area_px}
                for i, p in enumerate(result.weed_patches[:10], start=1)
            ],
        },
    }


def run_benchmark_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Run all 4 ambient lighting scenarios for side-by-side client comparison."""
    normalize_lighting = bool(payload.get("normalize_lighting", True))
    veg_method = payload.get("veg_method", "otsu")
    detector = VegetationWeedDetector(
        DetectionConfig(normalize_lighting=normalize_lighting, veg_segmentation_method=veg_method)
    )

    scenarios = []
    for lighting in ("normal", "harsh_shadow", "overcast", "warm_sunset"):
        sample = generate_synthetic_field(lighting=lighting, include_stress=True)
        res = detector.analyze_image(sample.image_bgr)
        m = res.metrics
        scenarios.append(
            {
                "lighting": lighting,
                "label": lighting.replace("_", " ").title(),
                "input_img": _encode_png_data_url(res.original_bgr),
                "annotated_img": _encode_png_data_url(res.annotated_bgr),
                "crop_pct": m.crop_pct,
                "water_need_pct": m.water_need_pct,
                "fertilizer_need_pct": m.fertilizer_need_pct,
                "weed_pct": m.weed_pct,
            }
        )
    return {"scenarios": scenarios}


app = FastAPI(title="AgriVision AI — Vegetation, Weed, Water & Fertilizer Detection")


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyze")
async def api_analyze(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    try:
        return JSONResponse(content=run_analysis_payload(payload))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/benchmark")
async def api_benchmark(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    try:
        return JSONResponse(content=run_benchmark_payload(payload))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch the Precision Agriculture client website.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser.")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"Precision Agriculture Client Portal running at: {url}")
    print("Press Ctrl+C in this terminal to stop the server.")

    if not args.no_browser:
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
