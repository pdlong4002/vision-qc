"""Evaluate the backend PatchCore (CPU, ONNX) on MVTec AD, same protocol as the Kaggle notebook.

Run from backend/ (uses its venv):
    .venv\\Scripts\\python ..\\scripts\\eval_mvtec.py --root ..\\data\\mvtec --categories bottle
Compare with docs/EXPERIMENTS.md. `--max-bank 1000000000` reproduces the uncapped notebook bank
(bottle: image 100.0%, pixel 98.7%, bank 21,401).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.ml.autocrop import crop_box, find_product  # noqa: E402
from app.ml.feature_extractor import SIZE  # noqa: E402
from app.ml.patchcore import PatchCoreDetector  # noqa: E402


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney U form of ROC AUC (ties averaged), same value as sklearn roc_auc_score."""
    labels = labels.astype(bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def load_image(path: Path, auto_crop: bool = False) -> np.ndarray | None:
    img = Image.open(path).convert("RGB")
    if auto_crop:  # like the app: crop from the full-resolution photo (None: no product)
        arr = np.asarray(img)
        box = find_product(arr)
        if box is None:
            return None
        img = Image.fromarray(crop_box(arr, box))
    return np.asarray(img.resize((SIZE, SIZE), Image.BILINEAR))


def load_mask(path: Path | None) -> np.ndarray:
    if path is None:
        return np.zeros((SIZE, SIZE), dtype=np.uint8)
    m = Image.open(path).convert("L").resize((SIZE, SIZE), Image.NEAREST)
    return (np.asarray(m) > 127).astype(np.uint8)


def load_category(root: Path, cat: str, auto_crop: bool = False):
    """Train/good images, test images, labels (defect = True), masks, and photos with no product."""
    d = root / cat
    loaded = [load_image(p, auto_crop) for p in sorted((d / "train" / "good").glob("*.png"))]
    train = [x for x in loaded if x is not None]
    missed = len(loaded) - len(train)
    test, labels, masks = [], [], []
    for p in sorted((d / "test").glob("*/*.png")):
        defect = p.parent.name
        img = load_image(p, auto_crop)
        if img is None:  # auto-crop saw nothing: in the app this frame is "no product"
            missed += 1
            continue
        test.append(img)
        labels.append(defect != "good")
        gt = d / "ground_truth" / defect / f"{p.stem}_mask.png"
        masks.append(load_mask(gt if defect != "good" else None))
    if not train or not test:
        raise SystemExit(f"No images under {d} (expected train/good and test/*)")
    return train, test, np.array(labels), np.stack(masks), missed


def evaluate(
    root: Path, cat: str, max_bank: int, auto_crop: bool = False, shots: int = 0
) -> dict:
    train, test, labels, masks, missed = load_category(root, cat, auto_crop)
    if shots:  # few-shot comparison with the zero-shot detector (notebook 03)
        train = train[:shots]

    # notebook protocol: bank from all train images
    det = PatchCoreDetector(holdout=0, max_bank=max_bank)
    t0 = time.time()
    det.fit(train)
    t_fit = time.time() - t0
    t1 = time.time()
    scores, maps = det.score(test)
    t_inf = (time.time() - t1) / len(test)
    return {
        "labels": [int(x) for x in labels],  # popped by main(): per-image data for plots
        "scores": [round(float(x), 4) for x in scores],
        "image_auroc": auroc(labels, scores),
        # pixel AUROC needs the heatmap mapped back from the crop: not done for auto-crop
        "pixel_auroc": None if auto_crop else auroc(masks.ravel(), maps.ravel()),
        "no_product_found": missed,
        "n_train": len(train),
        "n_test": len(test),
        "bank_size": int(det.bank.shape[0]),
        "fit_s": round(t_fit, 1),
        "infer_ms_per_img": round(t_inf * 1000, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).parents[1] / "data" / "mvtec")
    ap.add_argument("--categories", nargs="+", default=["bottle"])
    ap.add_argument("--max-bank", type=int, default=PatchCoreDetector().max_bank)
    ap.add_argument("--auto-crop", action="store_true", help="crop the product first (image AUROC)")
    ap.add_argument("--shots", type=int, default=0, help="use only the first N train images")
    ap.add_argument("--out", type=Path, help="optional metrics.json path")
    ap.add_argument("--scores-out", type=Path, help="optional per-image labels/scores json")
    args = ap.parse_args()

    assert np.isclose(auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])), 0.75)
    results, per_image = {}, {}
    for cat in args.categories:
        r = evaluate(args.root, cat, args.max_bank, args.auto_crop, args.shots)
        per_image[cat] = {"labels": r.pop("labels"), "scores": r.pop("scores")}
        results[cat] = r
        pixel = "n/a" if r["pixel_auroc"] is None else f"{r['pixel_auroc']:.1%}"
        print(
            f"| {cat} | {r['image_auroc']:.1%} | {pixel} | {r['n_train']} / "
            f"{r['n_test']} | {r['bank_size']:,} | {r['fit_s']} | {r['infer_ms_per_img']} |",
            flush=True,
        )
        if args.out:
            args.out.write_text(json.dumps(results, indent=2))
        if args.scores_out:
            args.scores_out.write_text(json.dumps(per_image))


if __name__ == "__main__":
    main()
