const LAYER_TITLES = {
  annotated: "Action Overlay (Water, Fertilizer & Weed Boxes)",
  zone_grid: "4×4 Precision Prescription Grid",
  classification: "Crop Health & Weed Segmentation Map",
  water_stress: "Water Need Stress Heatmap (Drought / Moisture)",
  fertilizer_stress: "Fertilizer Need Heatmap (Chlorosis / Nitrogen)",
  exg: "Excess Green (ExG = 2g - r - b) Index",
};

const state = {
  lighting: "harsh_shadow",
  uploadedDataUrl: null,
  filename: null,
  activeLayer: "annotated",
  lastResult: null,
};

const origImg = document.getElementById("origImg");
const layerImg = document.getElementById("layerImg");
const activeLayerTitle = document.getElementById("activeLayerTitle");
const sourceStatus = document.getElementById("sourceStatus");
const loadingOverlay = document.getElementById("loadingOverlay");

function setLoading(isLoading) {
  loadingOverlay.classList.toggle("hidden", !isLoading);
}

function renderActiveLayer() {
  if (!state.lastResult) return;
  origImg.src = state.lastResult.images.original;
  layerImg.src = state.lastResult.images[state.activeLayer];
  activeLayerTitle.textContent = LAYER_TITLES[state.activeLayer];
}

function zoneCssClass(action) {
  if (action.includes("Water") && action.includes("Fertilizer")) return "zone-both";
  if (action.includes("Water")) return "zone-water";
  if (action.includes("Fertilizer")) return "zone-fert";
  if (action.includes("Weed")) return "zone-weed";
  return "zone-ok";
}

function renderResult(data) {
  state.lastResult = data;
  const m = data.metrics;

  sourceStatus.textContent = `Active: ${data.source_label}`;
  document.getElementById("kpiHealthy").textContent = `${m.healthy_crop_pct.toFixed(1)}%`;
  document.getElementById("kpiHealthyPx").textContent = `${m.healthy_crop_pixels.toLocaleString()} px healthy`;

  document.getElementById("kpiWater").textContent = `${m.water_need_pct.toFixed(1)}%`;
  document.getElementById("kpiWaterPatches").textContent = `${m.water_patch_count} irrigation patches`;

  document.getElementById("kpiFert").textContent = `${m.fertilizer_need_pct.toFixed(1)}%`;
  document.getElementById("kpiFertPatches").textContent = `${m.fertilizer_patch_count} chlorosis patches`;

  document.getElementById("kpiWeed").textContent = `${m.weed_pct.toFixed(1)}%`;
  document.getElementById("kpiWeedPatches").textContent = `${m.weed_patch_count} weed patches`;

  document.getElementById("kpiSoil").textContent = `${m.soil_pct.toFixed(1)}%`;
  document.getElementById("kpiRes").textContent = `Resolution: ${data.resolution}`;

  renderActiveLayer();

  const zoneMatrix = document.getElementById("zoneMatrix");
  zoneMatrix.innerHTML = data.zones
    .map(
      (z) => `
      <div class="zone-cell ${zoneCssClass(z.recommended_action)}">
        <strong>${z.zone_id} · ${z.recommended_action}</strong>
        <div>Water: ${z.water_need_of_crop_pct.toFixed(0)}% | Fert: ${z.fertilizer_need_of_crop_pct.toFixed(0)}%</div>
        <div>Weed: ${z.weed_pct.toFixed(1)}%</div>
      </div>`
    )
    .join("");

  const patchLists = document.getElementById("patchLists");
  const rows = [
    ...data.patches.water.map((p) => ({ ...p, cls: "tag-water", label: "Irrigate" })),
    ...data.patches.fertilizer.map((p) => ({ ...p, cls: "tag-fert", label: "Fertilize" })),
    ...data.patches.weed.map((p) => ({ ...p, cls: "tag-weed", label: "Remove Weed" })),
  ];

  patchLists.innerHTML =
    rows.length === 0
      ? '<div class="patch-item">No stress or weed intervention patches detected.</div>'
      : rows
          .slice(0, 12)
          .map(
            (p) => `
            <div class="patch-item">
              <span><strong class="${p.cls}">${p.id}</strong> · ${p.label}</span>
              <span>box (${p.x}, ${p.y}, ${p.w}×${p.h}) · ${p.area_px} px</span>
            </div>`
          )
          .join("");
}

async function analyzeField() {
  setLoading(true);
  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        lighting: state.lighting,
        include_stress: true,
        normalize_lighting: document.getElementById("normalizeLighting").checked,
        veg_method: document.getElementById("vegMethod").value,
        image_data_url: state.uploadedDataUrl,
        filename: state.filename,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Analysis failed.");
    renderResult(data);
  } catch (err) {
    alert(`Error: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

async function runBenchmark() {
  setLoading(true);
  try {
    const resp = await fetch("/api/benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        normalize_lighting: document.getElementById("normalizeLighting").checked,
        veg_method: document.getElementById("vegMethod").value,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Benchmark failed.");

    const section = document.getElementById("benchmarkSection");
    section.classList.remove("hidden");
    document.getElementById("benchmarkGrid").innerHTML = data.scenarios
      .map(
        (s) => `
        <div class="bench-card">
          <img src="${s.annotated_img}" alt="${s.label}" />
          <div class="bench-body">
            <strong>${s.label}</strong>
            <div>Crop: ${s.crop_pct.toFixed(1)}% · Weed: ${s.weed_pct.toFixed(1)}%</div>
            <div>Water: ${s.water_need_pct.toFixed(1)}% · Fert: ${s.fertilizer_need_pct.toFixed(1)}%</div>
          </div>
        </div>`
      )
      .join("");
    section.scrollIntoView({ behavior: "smooth" });
  } catch (err) {
    alert(`Error: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

document.querySelectorAll(".btn-scenario").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".btn-scenario").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.lighting = btn.dataset.lighting;
    state.uploadedDataUrl = null;
    state.filename = null;
    analyzeField();
  });
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.activeLayer = btn.dataset.layer;
    renderActiveLayer();
  });
});

document.getElementById("normalizeLighting").addEventListener("change", analyzeField);
document.getElementById("vegMethod").addEventListener("change", analyzeField);
document.getElementById("runBenchmarkBtn").addEventListener("click", runBenchmark);
document.getElementById("printReportBtn").addEventListener("click", () => window.print());

document.getElementById("imageUpload").addEventListener("change", (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    state.uploadedDataUrl = reader.result;
    state.filename = file.name;
    document.querySelectorAll(".btn-scenario").forEach((b) => b.classList.remove("active"));
    analyzeField();
  };
  reader.readAsDataURL(file);
});

analyzeField();
