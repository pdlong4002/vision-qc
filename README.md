<div align="center">

<img src="frontend/public/logo.svg" alt="Vision QC logo" width="88">

# Vision QC

**Visual defect inspection that learns from good photos only.**<br>
No defect labels, no GPU at inference: add a product, show it what normal looks like, and it flags anything that differs.

<p>
<a href="#results"><img alt="MVTec AD image AUROC 98.4%" src="https://img.shields.io/badge/MVTec%20AD%20AUROC-98.4%25-2ea44f"></a>
<img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white">
<img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
<img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED?logo=onnx&logoColor=white">
<img alt="React 19" src="https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black">
<img alt="Gemini optional" src="https://img.shields.io/badge/Gemini-optional-8E75B2?logo=googlegemini&logoColor=white">
<a href="https://huggingface.co/Fushi21/vision-qc-models"><img alt="Models on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20models-Hugging%20Face-FFD21E"></a>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

<p>
<a href="#screenshots">Screenshots</a> &nbsp;|&nbsp;
<a href="#how-it-works">How it works</a> &nbsp;|&nbsp;
<a href="#results">Results</a> &nbsp;|&nbsp;
<a href="#quick-start">Quick start</a> &nbsp;|&nbsp;
<a href="#api">API</a> &nbsp;|&nbsp;
<a href="https://huggingface.co/Fushi21/vision-qc-models">Models 🤗</a>
</p>

</div>

Vision QC is a multi-product inspection web app. For each product you upload defect-free reference photos; the app
builds an anomaly detector (PatchCore) that scores every new photo, camera frame or video and shows **where** it looks
wrong with a heatmap. With fewer than 20 photos it starts right away with a zero-shot CLIP model (WinCLIP), and an
optional Gemini assistant describes defects and answers questions about them.

## Highlights

- **Labels not needed.** 20–200 good photos per product; a model builds in about a minute on a laptop CPU.
- **Accurate on CPU.** PatchCore with ONNX Runtime + NumPy reaches **98.4% image AUROC** on all 15 MVTec AD categories, ~0.2–0.5 s per photo.
- **Starts with 0 photos.** Zero-shot WinCLIP (93% AUROC with a single good photo) until there are enough for PatchCore.
- **Keeps itself honest.** Flags suspicious reference photos (leave-one-out), learns from "false alarm / missed defect" marks, and warns when lighting or the camera drift.
- **Photo, camera, video and live.** Video is scored in the browser's sampled frames; the clip is judged by its worst moment.
- **QC dashboard.** Defect rate per day, score distribution, where defects keep appearing, and a printable daily report.
- **AI assistant (optional).** Gemini describes a defect (type, location, severity) and answers follow-up questions per inspection.

## Contents

1. [Screenshots](#screenshots)
2. [How it works](#how-it-works)
3. [Results](#results)
4. [Quick start](#quick-start)
5. [Configuration](#configuration)
6. [Notebooks and benchmarks](#notebooks-and-benchmarks)
7. [Repository layout](#repository-layout)
8. [API](#api)
9. [Documentation](#documentation)
10. [Data and acknowledgements](#data-and-acknowledgements)
11. [License](#license)

## Screenshots

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/products.png" alt="Products page with product cards">
      <p><b>Products.</b> One card per product with its status, photo count and threshold.</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/references.png" alt="Reference photos with a CHECK badge on a suspicious photo">
      <p><b>Reference photos.</b> Upload good photos and build. A photo that scores like a defect against the others gets a <i>CHECK</i> badge.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/inspect.png" alt="Inspect page: a defective cashew with heatmap, verdict, AI description and chat">
      <p><b>Inspect.</b> Verdict, score vs. threshold, heatmap and an outline of the flagged area in about a second; Gemini compares with a good photo, describes the defect and answers questions.</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/insights.png" alt="Insights: drift, score histogram, per-day charts, defect map and QC report">
      <p><b>Insights.</b> Drift check, score distribution, inspections and median score per day, and where defects appear.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/history.png" alt="History table with feedback buttons and AI chat links">
      <p><b>History.</b> Mark wrong results to recalibrate the threshold, and reopen any defect's AI chat.</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/report.png" alt="Printable daily QC report">
      <p><b>QC report.</b> One printable page per day: totals and every defect with its photo and AI description.</p>
    </td>
  </tr>
</table>

## How it works

<p align="center"><img src="docs/diagrams/pipeline.png" alt="Pipeline: build a memory bank and threshold from good photos, inspect new photos, improve from History marks" width="100%"></p>

- **PatchCore** keeps a compact memory bank of patch features from good photos. A new photo is scored by how far its
  patches are from the nearest good ones; the heatmap shows where.
- **Fewer than 20 photos:** **WinCLIP** compares 2×2 and 3×3 patch windows with CLIP prompts ("flawless object" vs
  "damaged object") and with the few good photos. Exported to ONNX, run on CPU, no training.
- **Data quality loop:** every build scores each reference photo against the others (leave-one-out) to catch defective
  "good" photos; History marks re-calibrate the threshold; recent scores are compared with the build's good photos to
  detect drift.
- **Gemini** (only if a key is set, only for defects, on request): a good reference photo, the inspected photo and its
  hottest heatmap region go to the model, which compares them before concluding; descriptions are cached and
  validated against a JSON schema.

### Architecture

<p align="center"><img src="docs/diagrams/architecture.png" alt="Architecture: React app, nginx, FastAPI, services, NumPy + ONNX Runtime, SQLite and files; Kaggle, Hugging Face, Gemini and GitHub outside" width="100%"></p>

The diagrams are Excalidraw files (`docs/diagrams/*.excalidraw`); open them at excalidraw.com or with the VS Code extension to edit.

## Results

**MVTec AD, all 15 categories.** The backend (ONNX Runtime + NumPy on CPU) matches the PyTorch GPU reference within
0.14 pt.

| | Image AUROC | Pixel AUROC | Inference |
|---|---|---|---|
| **Backend** (ONNX on CPU, bank ≤ 5,000) | **98.4%** | **98.2%** | ~0.22 s / image (Kaggle CPU) |
| Reference notebook (PyTorch on GPU, bank 10%) | 98.5% | 98.2% | GPU |

**With few good photos** (mean image AUROC, 15 categories; same backend code; *k* = good photos used):

| Good photos (*k*) | WinCLIP (zero-/few-shot) | PatchCore |
|---|---|---|
| 0 | 88.6% | — |
| 1 | **93.0%** | 82.0% |
| 5 | **94.3%** | 89.2% |
| all (~200) | — | **98.4%** |

WinCLIP matches the paper with one photo (93.0% vs 93.1%); zero-shot is about 2 pt lower (resizing instead of
center-cropping, and generic prompts). CLIP takes 3–10 s per photo on a laptop CPU, so zero-shot products inspect photos
only. Full methodology and every run: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

PatchCore is not trained by gradient descent, so there is no loss curve. These are the views that matter:

<table>
  <tr>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/figures/auroc_by_category-dark.png">
        <img alt="Image and pixel AUROC for the 15 MVTec AD categories" src="docs/figures/auroc_by_category-light.png">
      </picture>
      <p><b>AUROC per category.</b> CPU backend vs. GPU notebook: within 1.3 pt everywhere.</p>
    </td>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/figures/bottle_scores-dark.png">
        <img alt="Bottle: ROC curve and score histograms of good vs defective photos" src="docs/figures/bottle_scores-light.png">
      </picture>
      <p><b>Score separation (bottle).</b> Good and defective photos fall on clearly different sides of the threshold.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/figures/bank_tradeoff-dark.png">
        <img alt="Latency vs memory bank size, and AUROC change from the 5,000 cap" src="docs/figures/bank_tradeoff-light.png">
      </picture>
      <p><b>Memory bank size.</b> Capping at 5,000 patches cuts latency ~3× for −0.14 pt AUROC on average.</p>
    </td>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/figures/threshold_rules-dark.png">
        <img alt="Worst-case false-alarm rate of three automatic threshold rules" src="docs/figures/threshold_rules-light.png">
      </picture>
      <p><b>Automatic threshold.</b> Rules compared on held-out photos. The app now uses mean + 3σ of every good photo's leave-one-out score: 2–3× fewer false alarms than a few hold-outs, same recall.</p>
    </td>
  </tr>
</table>

> Regenerate the figures with `scripts/make_figures.py`. Data quality checks on real photos (a broken cashew slipped
> into 49 good ones is the only photo flagged) are in EXPERIMENTS Run 7.

## Quick start

Windows commands; on Linux/macOS use `.venv/bin/python`.

**1. Get the models** (not in git): download them from
[Hugging Face](https://huggingface.co/Fushi21/vision-qc-models) into `models/`, checksums verified.

```powershell
python scripts/download_models.py                  # backbone 99 MB + zero-shot CLIP 470 MB
python scripts/download_models.py --skip-zeroshot  # PatchCore only
```

They can also be re-exported with the Kaggle notebooks below.

**2. Backend**

```powershell
cd backend
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,ml]"
.venv\Scripts\python -m uvicorn app.main:app --reload   # http://localhost:8000/docs
```

**3. Frontend** (new terminal)

```powershell
cd frontend
npm install
npm run dev                                            # http://localhost:5173
```

**4. Optional: AI assistant.** Copy `.env.example` to `backend/.env` and set `VQC_GEMINI_API_KEY`. Without it the app
runs normally and hides the AI features.

**5. Check the installation**

```powershell
cd backend; .venv\Scripts\python -m pytest -q    # runs without any model file (fake encoders)
cd ..\frontend; npm run lint; npm run build
```

The database is SQLite under `data/`; migrations run automatically on start.

**Or with Docker** (after step 1; `backend/.env` is picked up if present):

```powershell
docker compose up --build        # http://localhost:8080 (nginx serves the app and proxies /api)
```

`data/` and `models/` are mounted into the backend container, never baked into the images.

## Configuration

All settings are environment variables (or `backend/.env`) with the `VQC_` prefix.

| Variable | Default | When to change it |
|---|---|---|
| `VQC_MIN_GOOD_IMAGES` | `20` | Photos needed for PatchCore; below it, zero-shot |
| `VQC_DATA_DIR` / `VQC_MODELS_DIR` | `data/`, `models/` | Keep photos or models elsewhere |
| `VQC_BACKBONE_PATH` / `VQC_ZEROSHOT_DIR` | `models/backbone/…`, `models/zeroshot/` | Custom model locations |
| `VQC_GEMINI_API_KEY` | empty (AI off) | Turn on defect description and chat |
| `VQC_GEMINI_MODEL` | `gemini-3.5-flash-lite` | A stronger model, if it is not overloaded |
| `VQC_AI_ENABLED` | `true` | Switch the AI off while keeping the key |
| `VQC_AI_CHAT_MAX_MESSAGES` | `20` | Questions per inspection (cost cap) |
| `VQC_MAX_UPLOAD_MB` | `20` | Largest accepted file (413 above it) |
| `VQC_LOG_LEVEL` | `INFO` | `DEBUG` when investigating |
| `VQC_CORS_ORIGINS` | `["http://localhost:5173"]` | Frontend served from another origin |

## Notebooks and benchmarks

Notebooks are generated by `python notebooks/make_notebook.py` (CI checks they are up to date).

| Notebook / script | What it does | Needs |
|---|---|---|
| `01_patchcore_mvtec_kaggle.ipynb` | PyTorch PatchCore reference on MVTec AD, exports the backbone to ONNX | Kaggle GPU |
| `02_eval_backend_kaggle.ipynb` | Runs the exact backend CPU code on all 15 categories | Kaggle CPU |
| `03_winclip_zeroshot_kaggle.ipynb` | Exports CLIP for WinCLIP, checks ONNX vs torch, evaluates k = 0/1/5 against PatchCore | Kaggle GPU |
| `scripts/download_models.py` | Downloads the ONNX models from Hugging Face | — |
| `scripts/eval_mvtec.py` | Local MVTec evaluation (`--shots k`, `--auto-crop`) | CPU |
| `scripts/make_figures.py` | The README figures | CPU |

## Repository layout

```text
backend/
  app/api/routes/       thin FastAPI routes: products, inspect, images, ai, health
  app/services/         product_service (DB, builds, calibration, stats), ai_service + vlm (Gemini)
  app/ml/               patchcore, zeroshot (WinCLIP), feature_extractor (ONNX), autocrop
  app/schemas/, app/db.py, migrations/   Pydantic schemas, SQLModel tables, Alembic
  tests/                pytest; fake encoders so CI needs no model files
frontend/src/
  pages/                Products, Reference photos, Inspect, History, Insights, Guide
  components/           design-system pieces (bold blocks), heatmap viewer, AI panel
notebooks/              generated Kaggle notebooks (make_notebook.py)
scripts/                model download, MVTec evaluation, figures
docs/                   EXPERIMENTS (all measurements), results/ (raw metrics JSON), figures, screenshots, diagrams
```

## API

<details>
<summary>All endpoints (interactive docs at <code>/docs</code> when the backend runs)</summary>

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Health check |
| POST / GET | `/api/products` | Create / list products |
| GET / PATCH / DELETE | `/api/products/{id}` | Product details / rename, threshold, auto-crop / delete |
| POST / GET | `/api/products/{id}/good-images` | Upload / list reference photos |
| DELETE | `/api/products/{id}/good-images/{image_id}` | Delete a reference photo (drops the model if it used it) |
| POST | `/api/products/{id}/build?full=` | Build: zero-shot below `min_good_images` photos, else PatchCore (incremental unless `full=true`) |
| GET | `/api/products/{id}/build` | Latest build job with progress |
| POST | `/api/inspect/{id}?save=` | Inspect one image → score + heatmap |
| POST | `/api/inspect/{id}/frames` | Score up to 32 video frames (not stored) |
| GET | `/api/products/{id}/inspections` | Inspection history |
| GET | `/api/products/{id}/inspections/{iid}` | One inspection (with its cached AI description) |
| PUT | `/api/products/{id}/inspections/{iid}/feedback` | Mark a false alarm / missed defect → threshold re-calibrated |
| POST | `/api/products/{id}/inspections/{iid}/to-reference` | Copy a false-alarm photo into the reference photos |
| GET | `/api/products/{id}/stats?tz_offset_minutes=` | Totals, score histogram, per-day stats, drift |
| GET | `/api/products/{id}/defect-map` | Mean heatmap of defects (where they appear) |
| GET | `/api/products/{id}/report?day=` | Printable HTML QC report of one day |
| GET | `/api/ai/status` | Whether the AI assistant is on |
| POST | `/api/products/{id}/inspections/{iid}/describe?refresh=` | Gemini defect description (cached; `refresh=true` asks again; sends the photo to Google) |
| GET / POST | `/api/products/{id}/inspections/{iid}/chat` | Chat history / ask a question about a defect (capped) |
| GET | `/api/images/{reference\|inspection}/{id}` | Stored image file |

</details>

## Documentation

- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): every measurement (benchmarks, trade-offs, real-photo checks).
- [Hugging Face: Fushi21/vision-qc-models](https://huggingface.co/Fushi21/vision-qc-models): the ONNX models, with a model card (inputs/outputs, export, licenses, SHA-256).
- The in-app **Guide** page explains how to use the app and read a result.

## Data and acknowledgements

Benchmarks use [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (CC BY-NC-SA 4.0); screenshots
show the author's own cashew photos. Methods: Roth et al., *Towards Total Recall in Industrial Anomaly Detection*
(PatchCore, CVPR 2022); Jeong et al., *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation* (CVPR 2023).
Built with [OpenCLIP](https://github.com/mlfoundations/open_clip), [ONNX Runtime](https://onnxruntime.ai),
[FastAPI](https://fastapi.tiangolo.com), [React](https://react.dev) and [Tailwind CSS](https://tailwindcss.com).

## License

[MIT](LICENSE) © 2026 [pdlong4002](https://github.com/pdlong4002). The MVTec AD dataset used for the benchmarks is not
included and keeps its own license (CC BY-NC-SA 4.0).
