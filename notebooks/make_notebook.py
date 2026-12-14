"""Generate the Kaggle notebooks (valid .ipynb) from the cells below.

Run:  python notebooks/make_notebook.py
- 01_patchcore_mvtec_kaggle.ipynb: torch PatchCore benchmark + ONNX export (GPU T4, Internet ON).
- 02_eval_backend_kaggle.ipynb: runs the *backend* CPU code, embedded from backend/ at generation
  time, on MVTec via scripts/eval_mvtec.py (no GPU needed, Internet ON). Re-run this script after
  changing backend code so notebook 02 embeds the latest version.

PatchCore is implemented from scratch (torch/torchvision only) — anomalib 1.2 breaks on
Kaggle's Python 3.13 / NumPy 2. The same algorithm is ported to backend/app/ml/patchcore.py.
"""

import json
from pathlib import Path

CELLS = [
    (
        "markdown",
        """# Vision QC - 01. PatchCore (from scratch) on MVTec AD

**Goal:** evaluate PatchCore per category (image AUROC, pixel AUROC) and export the backbone to ONNX
for the CPU backend.

Setup on Kaggle:
1. *Add Input* -> **MVTec AD** dataset.
2. Settings -> Accelerator **GPU T4**, **Internet ON**.
3. Run all. Outputs land in `/kaggle/working/exports`.""",
    ),
    ("code", "!pip install -q onnx onnxruntime"),
    (
        "code",
        """import glob, json, random, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

candidates = glob.glob('/kaggle/input/**/bottle/train/good', recursive=True)
assert candidates, 'MVTec AD not found - add the dataset as input'
MVTEC_ROOT = Path(candidates[0]).parents[2]
print('MVTEC_ROOT =', MVTEC_ROOT)

CATEGORIES = ['bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather', 'metal_nut',
              'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper']
SIZE = 256              # input resolution
CORESET_RATIO = 0.1     # keep 10% of patch features in the memory bank
OUT = Path('/kaggle/working/exports'); OUT.mkdir(parents=True, exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0); random.seed(0); np.random.seed(0)
print('device:', DEV, '| torch', torch.__version__)""",
    ),
    (
        "markdown",
        """## Feature extractor
WideResNet50 (ImageNet, frozen) up to `layer3`. **ImageNet normalization is baked into the model**,
so the input is RGB float32 NCHW in `[0, 1]` (same for the exported ONNX).""",
    ),
    (
        "code",
        """class FeatureExtractor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        m = torchvision.models.wide_resnet50_2(weights='IMAGENET1K_V1')
        self.stem = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
        self.layer2, self.layer3 = m.layer2, m.layer3
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        f2 = self.layer2(self.stem(x))
        return f2, self.layer3(f2)

fe = FeatureExtractor().eval().to(DEV)


def load_image(path):
    img = Image.open(path).convert('RGB').resize((SIZE, SIZE), Image.BILINEAR)
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0


def load_mask(path):
    if path is None:
        return np.zeros((SIZE, SIZE), dtype=np.uint8)
    m = Image.open(path).convert('L').resize((SIZE, SIZE), Image.NEAREST)
    return (np.asarray(m) > 127).astype(np.uint8)


@torch.no_grad()
def embed(x):
    \"\"\"x: B,3,H,W in [0,1] -> B,C,h,w locally-aware patch features (layer2 + upsampled layer3).\"\"\"
    f2, f3 = fe(x.to(DEV))
    f2 = F.avg_pool2d(f2, 3, 1, 1)
    f3 = F.avg_pool2d(f3, 3, 1, 1)
    f3 = F.interpolate(f3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
    return torch.cat([f2, f3], 1)


def batched_embed(tensors, bs=32):
    return torch.cat([embed(torch.stack(tensors[i:i + bs])) for i in range(0, len(tensors), bs)])""",
    ),
    (
        "markdown",
        "## PatchCore: greedy coreset memory bank + nearest-neighbour scoring",
    ),
    (
        "code",
        """@torch.no_grad()
def greedy_coreset(feats, ratio=CORESET_RATIO, proj_dim=128):
    \"\"\"Greedy k-center selection on a random projection (as in the PatchCore paper).\"\"\"
    n = feats.shape[0]
    k = max(1, int(n * ratio))
    proj = torch.randn(feats.shape[1], proj_dim, device=feats.device) / proj_dim ** 0.5
    z = feats @ proj
    idx = [random.randrange(n)]
    min_d = torch.cdist(z, z[idx]).squeeze(1)
    for _ in range(k - 1):
        i = int(torch.argmax(min_d))
        idx.append(i)
        min_d = torch.minimum(min_d, torch.cdist(z, z[i:i + 1]).squeeze(1))
    return feats[idx]


@torch.no_grad()
def build_bank(train_tensors):
    e = batched_embed(train_tensors)                    # N,C,h,w
    feats = e.permute(0, 2, 3, 1).reshape(-1, e.shape[1])
    return greedy_coreset(feats)


@torch.no_grad()
def score(bank, tensors, bs=16):
    \"\"\"Returns image scores (N,) and smoothed anomaly maps (N,SIZE,SIZE).\"\"\"
    scores, maps = [], []
    for i in range(0, len(tensors), bs):
        e = embed(torch.stack(tensors[i:i + bs]))
        B, C, h, w = e.shape
        q = e.permute(0, 2, 3, 1).reshape(-1, C)
        d = torch.cat([torch.cdist(qq, bank).min(1).values for qq in q.split(4096)])
        m = F.interpolate(d.view(B, 1, h, w), size=(SIZE, SIZE), mode='bilinear',
                          align_corners=False).squeeze(1).cpu().numpy()
        m = np.stack([gaussian_filter(a, sigma=4) for a in m])
        maps.append(m)
        scores.append(m.reshape(B, -1).max(1))
    return np.concatenate(scores), np.concatenate(maps)""",
    ),
    (
        "code",
        """def load_category(cat):
    root = MVTEC_ROOT / cat
    train = [load_image(p) for p in sorted((root / 'train' / 'good').glob('*.png'))]
    test, labels, masks = [], [], []
    for p in sorted((root / 'test').glob('*/*.png')):
        defect = p.parent.name
        test.append(load_image(p))
        labels.append(0 if defect == 'good' else 1)
        mp = root / 'ground_truth' / defect / f'{p.stem}_mask.png'
        masks.append(load_mask(mp if defect != 'good' else None))
    return train, test, np.array(labels), np.stack(masks)


results = {}
for cat in CATEGORIES:
    t0 = time.time()
    train, test, labels, masks = load_category(cat)
    bank = build_bank(train)
    t_fit = time.time() - t0
    t1 = time.time()
    img_scores, maps = score(bank, test)
    t_inf = (time.time() - t1) / len(test)
    results[cat] = {
        'image_auroc': float(roc_auc_score(labels, img_scores)),
        'pixel_auroc': float(roc_auc_score(masks.ravel(), maps.ravel())),
        'n_train': len(train), 'n_test': len(test), 'bank_size': int(bank.shape[0]),
        'fit_s': round(t_fit, 1), 'infer_ms_per_img': round(t_inf * 1000, 1),
    }
    print(cat, results[cat])
    (OUT / 'metrics.json').write_text(json.dumps(results, indent=2))  # save progress
    del bank, maps
    torch.cuda.empty_cache()""",
    ),
    (
        "code",
        """import pandas as pd
df = pd.DataFrame(results).T
df.loc['mean', ['image_auroc', 'pixel_auroc']] = df[['image_auroc', 'pixel_auroc']].mean()
display(df)
(OUT / 'metrics.json').write_text(json.dumps(results, indent=2))""",
    ),
    (
        "markdown",
        "## Export backbone to ONNX (for the CPU backend)",
    ),
    (
        "code",
        """import onnxruntime as ort

fe_cpu = FeatureExtractor().eval()
onnx_path = OUT / 'wide_resnet50_l23.onnx'
dummy = torch.rand(1, 3, SIZE, SIZE)
torch.onnx.export(
    fe_cpu, dummy, onnx_path, input_names=['image'], output_names=['layer2', 'layer3'],
    dynamic_axes={'image': {0: 'batch'}, 'layer2': {0: 'batch'}, 'layer3': {0: 'batch'}},
    opset_version=17, dynamo=False,
)

sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
o2, o3 = sess.run(None, {'image': dummy.numpy()})
with torch.no_grad():
    t2, t3 = fe_cpu(dummy)
print('layer2', o2.shape, 'max diff', np.abs(o2 - t2.numpy()).max())
print('layer3', o3.shape, 'max diff', np.abs(o3 - t3.numpy()).max())
print(f'size: {onnx_path.stat().st_size / 1e6:.1f} MB')""",
    ),
    (
        "markdown",
        """## Next
- Download `exports/`: put `wide_resnet50_l23.onnx` into `vision-qc/models/backbone/` (never commit to git).
- Paste `metrics.json` / the table into `docs/EXPERIMENTS.md`.
- Reference (PatchCore paper, WRN50, 10% coreset): image AUROC ~99% on average.""",
    ),
]


def make_cell(kind: str, src: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def write(name: str, cells: list[tuple[str, str]]) -> None:
    nb = {
        "cells": [make_cell(k, src) for k, src in cells],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = Path(__file__).parent / name
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)


# ---- Notebook 02: evaluate the backend CPU code on Kaggle ----
REPO = Path(__file__).resolve().parents[1]
BACKEND_FILES = [
    "backend/app/__init__.py",
    "backend/app/core/__init__.py",
    "backend/app/core/config.py",
    "backend/app/ml/__init__.py",
    "backend/app/ml/autocrop.py",
    "backend/app/ml/base.py",
    "backend/app/ml/feature_extractor.py",
    "backend/app/ml/patchcore.py",
    "scripts/eval_mvtec.py",
]
# Hardest first (screw/pill check the max_bank=5000 cap), then the rest
EVAL_ORDER = [
    "screw", "pill", "toothbrush", "capsule", "carpet", "grid", "zipper", "wood",
    "cable", "hazelnut", "metal_nut", "tile", "leather", "transistor", "bottle",
]  # fmt: skip
# Same model definition as notebook 01 (taken from its cell, so the two can't drift)
FE_SRC = next(src for _, src in CELLS if "class FeatureExtractor" in src).split("\n\nfe = ")[0]
files = {f: (REPO / f).read_text(encoding="utf-8") for f in BACKEND_FILES}

CELLS_EVAL = [
    (
        "markdown",
        """# Vision QC - 02. Evaluate the backend PatchCore (CPU code) on MVTec AD

Runs the **exact backend code** (numpy + onnxruntime, `max_bank=5000`, embedded from the repo when
this notebook was generated) through `scripts/eval_mvtec.py`. Compare with Run 2 in `docs/EXPERIMENTS.md`.

Setup on Kaggle:
1. *Add Input* -> **MVTec AD** dataset.
2. Settings -> **Internet ON**. Accelerator is not needed (the backend is CPU code).
3. *Save Version* -> **Save & Run All** to run in the background (~5-10 min per category).
4. Download `/kaggle/working/metrics_backend.json` (rewritten after every category).""",
    ),
    ("code", "!pip install -q onnx onnxruntime pydantic-settings"),
    (
        "code",
        "import glob, json\nfrom pathlib import Path\n\nVQC = Path('/kaggle/working/vqc')\nFILES = "
        + json.dumps(files, indent=1)
        + """
for rel, src in FILES.items():
    (VQC / rel).parent.mkdir(parents=True, exist_ok=True)
    (VQC / rel).write_text(src)
print('wrote', len(FILES), 'files under', VQC)

candidates = glob.glob('/kaggle/input/**/bottle/train/good', recursive=True)
assert candidates, 'MVTec AD not found - add the dataset as input'
MVTEC_ROOT = Path(candidates[0]).parents[2]
print('MVTEC_ROOT =', MVTEC_ROOT)""",
    ),
    ("markdown", "## Export the backbone to ONNX (same model as notebook 01)"),
    (
        "code",
        """import numpy as np
import onnxruntime as ort
import torch
import torchvision

"""
        + FE_SRC
        + """


onnx_path = VQC / 'models' / 'backbone' / 'wide_resnet50_l23.onnx'  # backend default path
onnx_path.parent.mkdir(parents=True, exist_ok=True)
fe_cpu = FeatureExtractor().eval()
dummy = torch.rand(1, 3, 256, 256)
torch.onnx.export(
    fe_cpu, dummy, onnx_path, input_names=['image'], output_names=['layer2', 'layer3'],
    dynamic_axes={'image': {0: 'batch'}, 'layer2': {0: 'batch'}, 'layer3': {0: 'batch'}},
    opset_version=17, dynamo=False,
)
o2, _ = ort.InferenceSession(str(onnx_path)).run(None, {'image': dummy.numpy()})
with torch.no_grad():
    print('max diff vs torch:', np.abs(o2 - fe_cpu(dummy)[0].numpy()).max())""",
    ),
    ("markdown", "## Run the backend eval (prints one table row per category)"),
    (
        "code",
        "CATEGORIES = "
        + json.dumps(EVAL_ORDER)
        + """  # trim to run fewer
OUT = '/kaggle/working/metrics_backend.json'
cats = ' '.join(CATEGORIES)
!cd {VQC}/backend && python ../scripts/eval_mvtec.py --root {MVTEC_ROOT} --categories {cats} --out {OUT}""",
    ),
    (
        "code",
        """r = json.loads(Path(OUT).read_text())
for k in ('image_auroc', 'pixel_auroc'):
    print(k, 'mean over', len(r), 'categories:', round(float(np.mean([v[k] for v in r.values()])), 4))""",
    ),
]

# ---- Notebook 03: WinCLIP zero-/few-shot: export the CLIP graphs + evaluate the backend code ----
ZS_FILES = BACKEND_FILES + ["backend/app/ml/zeroshot.py"]
zs_files = {f: (REPO / f).read_text(encoding="utf-8") for f in ZS_FILES}
# WinCLIP prompt ensemble (paper appendix / anomalib), "{}" = class name
NORMAL_STATES = [
    "{}", "flawless {}", "perfect {}", "unblemished {}",
    "{} without flaw", "{} without defect", "{} without damage",
]  # fmt: skip
ANOMALOUS_STATES = ["damaged {}", "{} with flaw", "{} with defect", "{} with damage"]
TEMPLATES = [
    "a cropped photo of the {}.", "a cropped photo of a {}.", "a close-up photo of a {}.",
    "a close-up photo of the {}.", "a bright photo of a {}.", "a bright photo of the {}.",
    "a dark photo of the {}.", "a dark photo of a {}.", "a jpeg corrupted photo of a {}.",
    "a jpeg corrupted photo of the {}.", "a blurry photo of the {}.", "a blurry photo of a {}.",
    "a photo of a {}.", "a photo of the {}.", "a photo of a small {}.", "a photo of the small {}.",
    "a photo of a large {}.", "a photo of the large {}.", "a photo of the {} for visual inspection.",
    "a photo of a {} for visual inspection.", "a photo of the {} for anomaly detection.",
    "a photo of a {} for anomaly detection.",
]  # fmt: skip

CELLS_ZS = [
    (
        "markdown",
        """# Vision QC - 03. WinCLIP zero-/few-shot: export for the CPU backend + evaluate on MVTec AD

For products with fewer good photos than PatchCore needs (Phase 4). This notebook:
1. exports CLIP ViT-B-16-plus-240 (laion400m_e31) as the two ONNX graphs + prompt embeddings the
   backend loads (`backend/app/ml/zeroshot.py`), and checks ONNX against torch;
2. evaluates the **backend scoring code** (embedded from the repo) with k = 0, 1, 5 good photos;
   only the CLIP encoder runs in torch on the GPU here (the CPU graphs are checked in step 1);
3. runs the backend PatchCore with the same k, for the comparison table.

Setup on Kaggle:
1. *Add Input* -> **MVTec AD** dataset.
2. Settings -> **Internet ON**, Accelerator -> **GPU T4 x1** (or P100).
3. *Save Version* -> **Save & Run All** (about 45-60 min: WinCLIP ~10 min, PatchCore k-shot ~30 min).
4. Download from the Output tab: the folder `exports/zeroshot/` (3 files, ~0.5 GB) and
   `exports/parity.json`, `exports/metrics_zeroshot.json`, `exports/metrics_patchcore_1shot.json`,
   `exports/metrics_patchcore_5shot.json`.""",
    ),
    ("code", "!pip install -q open_clip_torch==4.2.2 onnx onnxruntime pydantic-settings"),
    (
        "code",
        "import glob, json, sys, time\nfrom pathlib import Path\n\nVQC = Path('/kaggle/working/vqc')\nFILES = "
        + json.dumps(zs_files, indent=1)
        + """
for rel, src in FILES.items():
    (VQC / rel).parent.mkdir(parents=True, exist_ok=True)
    (VQC / rel).write_text(src)
print('wrote', len(FILES), 'files under', VQC)
sys.path[:0] = [str(VQC / 'backend'), str(VQC / 'scripts')]

candidates = glob.glob('/kaggle/input/**/bottle/train/good', recursive=True)
assert candidates, 'MVTec AD not found - add the dataset as input'
MVTEC_ROOT = Path(candidates[0]).parents[2]
EXPORTS = Path('/kaggle/working/exports')
ZS_DIR = EXPORTS / 'zeroshot'
ZS_DIR.mkdir(parents=True, exist_ok=True)
print('MVTEC_ROOT =', MVTEC_ROOT)""",
    ),
    ("markdown", "## Load CLIP and split the vision tower into the two graphs the backend runs"),
    (
        "code",
        """import numpy as np
import onnxruntime as ort
import open_clip
import torch

from app.core.config import settings
from app.ml import zeroshot as zs

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model, _, _ = open_clip.create_model_and_transforms('ViT-B-16-plus-240', pretrained='laion400m_e31')
model = model.eval()
for m in model.modules():  # plain softmax attention: simpler, well-supported ONNX graph
    if hasattr(m, 'use_sdpa'):
        m.use_sdpa = False
V = model.visual
assert tuple(V.grid_size) == (zs.GRID, zs.GRID), V.grid_size
assert V.pool_type == 'tok' and V.attn_pool is None and not V.final_ln_after_pool


class Tokens(torch.nn.Module):
    \"\"\"image in [0,1] -> normalized -> patch + class + position embeddings -> ln_pre\"\"\"

    def __init__(self, v):
        super().__init__()
        self.v = v
        self.register_buffer('mean', torch.tensor(open_clip.OPENAI_DATASET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(open_clip.OPENAI_DATASET_STD).view(1, 3, 1, 1))

    def forward(self, image):
        return self.v._embeds((image - self.mean) / self.std)


class Encode(torch.nn.Module):
    \"\"\"token sequence (any length) -> transformer -> ln_post -> projected class token, tokens\"\"\"

    def __init__(self, v):
        super().__init__()
        self.v = v

    def forward(self, tokens):
        pooled, toks = self.v._pool(self.v.transformer(tokens))
        return pooled @ self.v.proj, toks


tok_m, enc_m = Tokens(V).eval(), Encode(V).eval()
x = torch.rand(2, 3, zs.SIZE, zs.SIZE)
with torch.no_grad():  # the split must equal open_clip's own image encoder
    ref = model.encode_image((x - tok_m.mean) / tok_m.std)
    mine = enc_m(tok_m(x))[0]
print('split vs encode_image, max diff:', (ref - mine).abs().max().item())""",
    ),
    ("markdown", "## Prompt embeddings (class name 'object': the CPU side has no text encoder)"),
    (
        "code",
        "NORMAL_STATES = "
        + json.dumps(NORMAL_STATES)
        + "\nANOMALOUS_STATES = "
        + json.dumps(ANOMALOUS_STATES)
        + "\nTEMPLATES = "
        + json.dumps(TEMPLATES, indent=1)
        + """
tokenizer = open_clip.get_tokenizer('ViT-B-16-plus-240')


def text_embeds(name):
    out = []
    for states in (NORMAL_STATES, ANOMALOUS_STATES):
        prompts = [t.format(s.format(name)) for s in states for t in TEMPLATES]
        with torch.no_grad():
            e = model.encode_text(tokenizer(prompts)).float()
        e = (e / e.norm(dim=-1, keepdim=True)).mean(0)
        out.append(e / e.norm())
    return torch.stack(out).numpy()


TEXT = text_embeds('object')
np.save(ZS_DIR / 'winclip_text.npy', TEXT)
print('text', TEXT.shape)""",
    ),
    ("markdown", "## Export the two graphs and check ONNX against torch on a real image"),
    (
        "code",
        """torch.onnx.export(
    tok_m, x, ZS_DIR / 'winclip_tokens.onnx', input_names=['image'], output_names=['tokens'],
    dynamic_axes={'image': {0: 'batch'}, 'tokens': {0: 'batch'}}, opset_version=17, dynamo=False,
)
with torch.no_grad():
    t = tok_m(x)
torch.onnx.export(
    enc_m, t, ZS_DIR / 'winclip_encode.onnx', input_names=['tokens'],
    output_names=['pooled', 'patch_tokens'],
    dynamic_axes={'tokens': {0: 'n', 1: 'len'}, 'pooled': {0: 'n'}, 'patch_tokens': {0: 'n', 1: 'len_1'}},
    opset_version=17, dynamo=False,
)
for f in sorted(ZS_DIR.iterdir()):
    print(f.name, round(f.stat().st_size / 1e6, 1), 'MB')

from eval_mvtec import auroc, load_category  # noqa: E402


class TorchClip:
    \"\"\"Same interface as the backend's ClipOnnx, on the GPU (fast eval of the backend code).\"\"\"

    def __init__(self):
        self.tok, self.enc, self.text = Tokens(V).to(dev).eval(), Encode(V).to(dev).eval(), TEXT

    @torch.no_grad()
    def tokens(self, a):
        return self.tok(torch.from_numpy(a).to(dev)).float().cpu().numpy()

    @torch.no_grad()
    def encode(self, a):
        p, k = self.enc(torch.from_numpy(np.ascontiguousarray(a)).to(dev))
        return p.float().cpu().numpy(), k.float().cpu().numpy()


settings.zeroshot_dir = ZS_DIR
onnx_clip = zs.ClipOnnx(ZS_DIR)  # exactly what the backend loads
torch_clip = TorchClip()
img = load_category(MVTEC_ROOT, 'bottle')[1][0]  # a real test image
timing = {}
for name, clip in (('onnx', onnx_clip), ('torch', torch_clip)):
    zs.get_clip = lambda c=clip: c
    zs.embed([img])  # warm-up
    t0 = time.time()
    e = zs.embed([img])
    timing[name] = round(time.time() - t0, 3)
    if name == 'onnx':
        e_onnx = e
parity = {'embed_1_image_s': timing}
for a, b, part in zip(e_onnx[:2] + e_onnx[2], e[:2] + e[2], ['image', 'patches', 'win2', 'win3']):
    cos = (zs._unit(a) * zs._unit(b)).sum(-1)
    parity[part] = {'shape': list(a.shape), 'max_abs_diff': float(np.abs(a - b).max()),
                    'min_cosine': float(cos.min())}
(EXPORTS / 'parity.json').write_text(json.dumps(parity, indent=2))
print(json.dumps(parity, indent=2))
# a broken export must stop here: the eval below runs on torch and would still look fine
assert all(v['min_cosine'] > 0.999 for k, v in parity.items() if k != 'embed_1_image_s'), parity""",
    ),
    ("markdown", "## Evaluate the backend WinCLIP scoring (k = 0, 1, 5; k = 0 also with the class name)"),
    (
        "code",
        "CATEGORIES = "
        + json.dumps(EVAL_ORDER)
        + """  # trim to run fewer
SHOTS = [0, 1, 5]
zs.get_clip = lambda: torch_clip
results = {}


def row(det, test, labels, masks):
    scores, maps = det.score(test)
    good, bad = scores[~labels], scores[labels]
    return {
        'image_auroc': auroc(labels, scores),
        'pixel_auroc': auroc(masks.ravel(), maps.ravel()),
        'threshold': round(det.threshold, 4),
        'fpr': round(float((good >= det.threshold).mean()), 3),  # good flagged
        'tpr': round(float((bad >= det.threshold).mean()), 3),  # defects caught
        'good_q50': round(float(np.quantile(good, 0.5)), 4),
        'good_q95': round(float(np.quantile(good, 0.95)), 4),
    }


for cat in CATEGORIES:
    t0 = time.time()
    train, test, labels, masks, _ = load_category(MVTEC_ROOT, cat)
    results[cat] = {}
    for k in SHOTS:
        det = zs.ZeroShotDetector()
        det.fit(train[:k])
        results[cat][f'{k}shot'] = row(det, test, labels, masks)
    det = zs.ZeroShotDetector(text=text_embeds(cat.replace('_', ' ')))
    det.fit([])
    results[cat]['0shot_classname'] = row(det, test, labels, masks)
    print(cat, round(time.time() - t0), 's', {k: round(v['image_auroc'], 3) for k, v in results[cat].items()})
    (EXPORTS / 'metrics_zeroshot.json').write_text(json.dumps(results, indent=2))""",
    ),
    (
        "code",
        """import pandas as pd

variants = list(next(iter(results.values())))
table = pd.DataFrame({
    (v, m): {c: results[c][v][m] for c in results} for v in variants for m in ('image_auroc', 'pixel_auroc')
})
table.loc['mean'] = table.mean()
display(table.round(3))
# default thresholds for 0 / 1 photos: the backend needs ONE number per k for every product
for v in ('0shot', '1shot'):
    q95 = np.array([results[c][v]['good_q95'] for c in results])
    print(v, 'good-photo q95 per category: median', round(float(np.median(q95)), 4),
          'min', round(float(q95.min()), 4), 'max', round(float(q95.max()), 4))
print('5shot leave-one-out rule: mean FPR', np.mean([results[c]['5shot']['fpr'] for c in results]).round(3),
      'mean TPR', np.mean([results[c]['5shot']['tpr'] for c in results]).round(3))""",
    ),
    ("markdown", "## PatchCore (backend CPU code) with the same k, for the comparison"),
    (
        "code",
        """import torchvision

"""
        + FE_SRC
        + """


onnx_path = VQC / 'models' / 'backbone' / 'wide_resnet50_l23.onnx'  # backend default path
onnx_path.parent.mkdir(parents=True, exist_ok=True)
fe_cpu = FeatureExtractor().eval()
torch.onnx.export(
    fe_cpu, torch.rand(1, 3, 256, 256), onnx_path, input_names=['image'],
    output_names=['layer2', 'layer3'],
    dynamic_axes={'image': {0: 'batch'}, 'layer2': {0: 'batch'}, 'layer3': {0: 'batch'}},
    opset_version=17, dynamo=False,
)
cats = ' '.join(CATEGORIES)
for k in (1, 5):
    out = EXPORTS / f'metrics_patchcore_{k}shot.json'
    !cd {VQC}/backend && python ../scripts/eval_mvtec.py --root {MVTEC_ROOT} --categories {cats} --shots {k} --out {out}""",
    ),
    (
        "markdown",
        """## Next
- Put the 3 files of `exports/zeroshot/` into `vision-qc/models/zeroshot/` (git-ignored, never commit).
- Send `parity.json` and the 3 metrics json files back: they go into `docs/EXPERIMENTS.md`, and the printed
  good-photo q95 values set `DEFAULT_THRESHOLDS` in `backend/app/ml/zeroshot.py`.
- Sanity check against the WinCLIP paper (MVTec AD): a much lower mean image AUROC means a porting bug.""",
    ),
]

write("01_patchcore_mvtec_kaggle.ipynb", CELLS)
write("02_eval_backend_kaggle.ipynb", CELLS_EVAL)
write("03_winclip_zeroshot_kaggle.ipynb", CELLS_ZS)
