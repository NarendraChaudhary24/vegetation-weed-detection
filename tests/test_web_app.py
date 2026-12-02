"""Integration tests for the client presentation web backend."""

from __future__ import annotations

import base64
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import urllib.request

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vegetation_detector.sample_generator import generate_synthetic_field
from web_app import PresentationHandler, run_analysis_payload, run_benchmark_payload


def test_web_analysis_payload_demo_and_upload() -> None:
    demo = run_analysis_payload({"lighting": "harsh_shadow", "include_stress": True})
    assert demo["metrics"]["water_need_pixels"] > 0
    assert demo["metrics"]["fertilizer_need_pixels"] > 0
    assert demo["metrics"]["weed_pixels"] > 0
    assert len(demo["zones"]) == 16
    assert "zone_grid" in demo["images"]
    assert demo["images"]["annotated"].startswith("data:image/png;base64,")

    # Verify custom base64 upload path end-to-end.
    sample = generate_synthetic_field(lighting="normal", include_stress=True)
    ok, buf = cv2.imencode(".png", sample.image_bgr)
    assert ok
    data_url = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    uploaded = run_analysis_payload({"image_data_url": data_url, "filename": "drone_field.png"})
    assert uploaded["source_label"] == "drone_field.png"
    assert uploaded["metrics"]["crop_pixels"] > 0


def test_web_benchmark_payload() -> None:
    bench = run_benchmark_payload({"normalize_lighting": True, "veg_method": "otsu"})
    assert len(bench["scenarios"]) == 4


def test_web_http_server_serves_ui_and_api() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), PresentationHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Vegetation, Weed, Water &amp; Fertilizer Detection" in html

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/analyze",
            data=json.dumps({"lighting": "overcast"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert body["metrics"]["water_need_pixels"] > 0
            assert body["metrics"]["fertilizer_need_pixels"] > 0
    finally:
        server.shutdown()
        server.server_close()
