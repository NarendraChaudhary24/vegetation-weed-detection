# Vegetation & Weed Detection Using Image Processing

Precision agriculture computer vision pipeline that analyzes field imagery using **Excess Green (ExG)** color transformation indices combined with **K-Means unsupervised clustering** to accurately separate crops from unwanted weed vegetation under variable ambient field lighting.

## Key Features

- **Illumination-Robust Preprocessing**: Optional CIE `LAB` CLAHE luminance normalization + Gaussian denoising to stabilize uneven shadows and sunlit highlights without distorting leaf chromaticity.
- **Excess Green (ExG) Color Index**: Computes normalized chromaticity `(r, g, b)` coordinates and `ExG = 2g - r - b` (Woebbecke et al., 1995) to isolate vegetation from bare soil under varying brightness.
- **Unsupervised K-Means Crop vs. Weed Clustering**: Extracts brightness-invariant chromaticity features (`ExG`, `ExGR`, `NGRDI`, normalized `(g - b)/(g + b)`, `HSV Hue`) for vegetation pixels and applies `cv2.kmeans` (`KMEANS_PP_CENTERS`) to separate crop canopy from weed clusters.
- **Water Need Detection (Drought / Moisture Stress)**: Analyzes crop canopy saturation, normalized blue-green shift, and reduced `ExG` to pinpoint wilted/dehydrated crop patches (`Water1`, `Water2`, ...) needing irrigation.
- **Fertilizer Need Detection (Chlorosis / Nitrogen Deficiency)**: Combines `NGRDI = (g - r) / (g + r)`, yellow chroma `(r + g - 2b)`, and HSV hue shift to highlight chlorotic yellowing crop regions (`Fert1`, `Fert2`, ...) needing fertilizer.
- **4×4 Field Zone Prescription Grid**: Divides the field into zones (`R1C1`–`R4C4`) with targeted recommendations (`Water`, `Fertilizer`, `Weed Control`, or `Healthy`).
- **6-Panel Diagnostic Dashboard**: Generates `2×3` Matplotlib visualizations showing Original Imagery, ExG Heatmap, Crop Health & Weed Map, Water Need Map, Fertilizer Need Map, and the Action Prescription Grid.
- **Synthetic Field & Lighting Benchmark**: Includes a built-in generator for `normal`, `harsh_shadow`, `overcast`, and `warm_sunset` field conditions so you can test immediately in VS Code.

## Project Structure

```text
vegetation-weed-detection/
├── .vscode/
│   ├── launch.json          # One-click F5 Run/Debug presets for VS Code
│   └── settings.json        # Virtual environment & pytest discovery
├── src/vegetation_detector/
│   ├── preprocessing.py     # CLAHE lighting normalization & normalized RGB
│   ├── indices.py           # ExG, ExR, ExGR calculations
│   ├── clustering.py        # Vegetation segmentation & K-Means crop/weed clustering
│   ├── pipeline.py          # VegetationWeedDetector API & DetectionResult
│   ├── sample_generator.py  # Synthetic row-crop + weed imagery under variable lighting
│   └── visualization.py     # 4-panel Matplotlib diagnostic dashboard
├── tests/
│   └── test_detector.py     # Unit & lighting-robustness integration tests
├── main.py                  # CLI entry point
└── requirements.txt
```

## Running in VS Code (Client Website + CLI)

1. Open `vegetation-weed-detection` in VS Code (**File → Open Folder...**).
2. Press **`F5`** and select **Launch Client Presentation Website** (default).
   - It starts the local portal at `http://127.0.0.1:8000` and automatically opens it in your browser.
   - Upload any `.jpg`/`.png` field photo or switch live between `Harsh Shadow`, `Normal Sunlight`, `Overcast Sky`, and `Warm Sunset`, inspect **Water Need** & **Fertilizer Need** heatmaps, view the **4×4 Zone Prescription Grid**, and click **Export / Print Client Report**.
3. Other `F5` presets in `.vscode/launch.json`:
   - **Run Weed, Water & Fertilizer Demo (Harsh Shadow)**
   - **Run Lighting Robustness Benchmark**
   - **Run Detection on Custom Image**

### Terminal Commands

Launch the client website from VS Code's integrated terminal:

```powershell
.\.venv\Scripts\python.exe web_app.py
```

Run the demo on a shadowed field image (saves outputs to `outputs/`):

```powershell
python main.py --lighting harsh_shadow --show
```

Run the 4-condition ambient lighting benchmark:

```powershell
python main.py --lighting-benchmark --show
```

Analyze your own field photo:

```powershell
python main.py --image path/to/your_field_image.jpg --show
```

Run the automated test suite:

```powershell
pytest -v
```
