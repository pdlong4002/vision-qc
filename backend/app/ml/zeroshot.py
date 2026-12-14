"""WinCLIP / WinCLIP+ (Jeong et al., CVPR 2023) on CPU: numpy + onnxruntime, no torch.

For products with fewer good photos than PatchCore needs. 0 photos = zero-shot: CLIP compares the
image, and every 2x2 / 3x3 window of its 15x15 patch grid, with "normal" vs "damaged object" text.
1+ photos = few-shot: windows and patches are also compared with the reference photos' ones.
Port of anomalib's WinClipModel (scales 2 and 3, stride 1, temperature 0.07, harmonic aggregation).

CLIP ViT-B-16-plus-240 (laion400m_e31) is exported by notebook 03 as two graphs, so the window
layout lives here (not baked into the graph) and the backend gathers the window tokens itself:
    winclip_tokens.onnx  image [0,1] (B,3,240,240) -> tokens (B,226,896): normalized, patch + class
                         + position embeddings, ln_pre
    winclip_encode.onnx  tokens (N,L,896) -> pooled (N,640) projected class token,
                         tokens (N,L-1,896) after ln_post
    winclip_text.npy     (2,640) unit embeddings of the normal / anomalous prompt ensembles,
                         class name "object" (no text encoder on the CPU side)
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from app.core.config import settings
from app.ml.base import AnomalyDetector, AnomalyResult
from app.ml.feature_extractor import SIZE as MAP_SIZE
from app.ml.feature_extractor import resize_bilinear

Progress = Callable[[float], None]

SIZE, PATCH = 240, 16
GRID = SIZE // PATCH  # 15x15 patches
SCALES = (2, 3)  # window sizes in patches
TEMPERATURE = 0.07
WINDOW_BATCH = 1024  # window sequences per ONNX call
# Used with 0 / 1 photos (no leave-one-out possible); the score scales differ, hence two.
# Median over MVTec categories of the 95th percentile of good-photo scores (EXPERIMENTS Run 8);
# per category it ranges 0.37-0.52 (0 photos) and 0.23-0.32 (1 photo): one number can't fit
# every product, so History labels are the real calibration here.
DEFAULT_THRESHOLDS = {0: 0.445, 1: 0.271}
FEW_SHOT_MARGIN = 1.05  # 2+ photos: threshold = margin x highest leave-one-out score


def _noop(_: float) -> None:
    pass


class Embeds(NamedTuple):
    image: np.ndarray  # (B, 640) whole-image embedding
    patches: np.ndarray  # (B, GRID*GRID, 896) patch tokens
    windows: tuple[np.ndarray, ...]  # per scale: (B, n_windows, 640)


@lru_cache
def window_masks(k: int, grid: int = GRID) -> np.ndarray:
    """(n_windows, k*k) patch indices of every k x k window (stride 1) on the grid."""
    corners = [(i, j) for i in range(grid - k + 1) for j in range(grid - k + 1)]
    return np.array(
        [[(i + a) * grid + j + b for a in range(k) for b in range(k)] for i, j in corners]
    )


def harmonic_aggregation(scores: np.ndarray, masks: np.ndarray, grid: int = GRID) -> np.ndarray:
    """(B, n_windows) window scores -> (B, grid*grid): per patch, the harmonic mean of the
    windows that contain it (one low window score keeps the patch low)."""
    inc = np.zeros((masks.shape[0], grid * grid), np.float32)
    inc[np.arange(len(masks))[:, None], masks] = 1
    with np.errstate(divide="ignore", invalid="ignore"):
        out = inc.sum(0) / ((1 / scores) @ inc)
    return np.nan_to_num(out, posinf=0.0).astype(np.float32)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def class_prob(emb: np.ndarray, text: np.ndarray) -> np.ndarray:
    """Probability of the anomalous prompt (softmax over normal / anomalous)."""
    logits = _unit(emb) @ text.T / TEMPERATURE
    logits -= logits.max(-1, keepdims=True)
    e = np.exp(logits)
    return (e[..., 1] / e.sum(-1)).astype(np.float32)


def association(emb: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(B, n, D) vs reference (M, D): (1 - best cosine) / 2 per embedding."""
    return ((1 - (_unit(emb) @ _unit(ref).T).max(-1)) / 2).astype(np.float32)


def preprocess(image: np.ndarray) -> np.ndarray:
    """RGB uint8 HxWx3 -> 3xSIZExSIZE float32 in [0, 1] (CLIP normalization is in the graph)."""
    img = Image.fromarray(image).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0


class ClipOnnx:
    def __init__(self, folder: Path) -> None:
        import onnxruntime as ort  # heavy, optional [ml] extra

        opts = ort.SessionOptions()
        opts.add_session_config_entry(
            "session.intra_op.allow_spinning", "0"
        )  # see feature_extractor

        def session(name: str):
            return ort.InferenceSession(
                str(folder / name), opts, providers=["CPUExecutionProvider"]
            )

        self._tokens, self._encode = session("winclip_tokens.onnx"), session("winclip_encode.onnx")
        self.text = np.load(folder / "winclip_text.npy").astype(np.float32)

    def tokens(self, x: np.ndarray) -> np.ndarray:
        return self._tokens.run(None, {"image": x})[0]

    def encode(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pooled, tokens = self._encode.run(None, {"tokens": np.ascontiguousarray(t)})
        return pooled, tokens


@lru_cache
def get_clip() -> ClipOnnx:
    folder = settings.zeroshot_dir
    if not (folder / "winclip_encode.onnx").is_file():
        raise RuntimeError(
            f"Zero-shot model not installed (expected notebook 03's exports in {folder}); "
            f"or upload at least {settings.min_good_images} good photos"
        )
    return ClipOnnx(folder)


def embed(images: list[np.ndarray], progress: Progress = _noop, batch: int = 4) -> Embeds:
    clip = get_clip()
    parts: list[Embeds] = []
    for i in range(0, len(images), batch):
        x = np.stack([preprocess(img) for img in images[i : i + batch]])
        t = clip.tokens(x)  # B, 1 + GRID*GRID, width
        pooled, patches = clip.encode(t)
        windows = []
        for k in SCALES:
            masks = window_masks(k)
            # class token + the window's patch tokens (+1: index 0 is the class token)
            idx = np.concatenate([np.zeros((len(masks), 1), int), masks + 1], 1)
            w = t[:, idx].reshape(-1, idx.shape[1], t.shape[-1])
            p = np.concatenate(
                [clip.encode(w[j : j + WINDOW_BATCH])[0] for j in range(0, len(w), WINDOW_BATCH)]
            )
            windows.append(p.reshape(len(x), len(masks), -1))
        parts.append(Embeds(pooled, patches, tuple(windows)))
        progress(min(1.0, (i + batch) / len(images)))
    return Embeds(
        np.concatenate([p.image for p in parts]),
        np.concatenate([p.patches for p in parts]),
        tuple(np.concatenate([p.windows[s] for p in parts]) for s in range(len(SCALES))),
    )


def _select(e: Embeds, keep: np.ndarray) -> Embeds:
    return Embeds(e.image[keep], e.patches[keep], tuple(w[keep] for w in e.windows))


class ZeroShotDetector(AnomalyDetector):
    name = "winclip"

    def __init__(self, threshold: float = DEFAULT_THRESHOLDS[0], text: np.ndarray | None = None):
        super().__init__(threshold)
        self.text = text  # None: the installed prompt embeddings ("object")
        self.refs: Embeds | None = None
        self.ref_scores = np.zeros(0, dtype=np.float32)  # leave-one-out score per fit input
        self._fit_threshold = threshold

    def fit(
        self,
        good_images: list[np.ndarray],
        progress: Progress = _noop,
        calibrate: list[bool] | None = None,
    ) -> None:
        """Remember the reference photos (none: zero-shot). With 2+ photos each one is scored
        against the others, and the threshold sits just above the highest of those scores
        (only photos with `calibrate[i]` True count: a confirmed false alarm scores high)."""
        k = len(good_images)
        get_clip()  # load now: a missing model fails the build, not the first inspection
        self.refs = embed(good_images, lambda f: progress(0.9 * f)) if k else None
        self.threshold = DEFAULT_THRESHOLDS[min(k, 1)]
        if k == 1:
            self.ref_scores = self._scores(self.refs, None)[0]
        elif k >= 2:
            ids = np.arange(k)
            self.ref_scores = np.array(
                [
                    self._scores(_select(self.refs, [i]), _select(self.refs, ids != i))[0][0]
                    for i in ids
                ],
                dtype=np.float32,
            )
            keep = np.ones(k, bool) if calibrate is None else np.asarray(calibrate, bool)
            counted = self.ref_scores[keep] if keep.any() else self.ref_scores
            self.threshold = float(counted.max() * FEW_SHOT_MARGIN)
        else:
            self.ref_scores = np.zeros(0, dtype=np.float32)
        self._fit_threshold = self.threshold
        progress(1.0)

    def auto_threshold(self) -> float:
        """The threshold `fit` chose (the service overwrites `.threshold` with the DB value)."""
        return self._fit_threshold

    def _scores(self, e: Embeds, refs: Embeds | None) -> tuple[np.ndarray, np.ndarray]:
        """Image scores (B,) and patch-grid maps (B, GRID*GRID), as anomalib's forward."""
        text = self.text if self.text is not None else get_clip().text
        image_p = class_prob(e.image, text)
        zero = [np.repeat(image_p[:, None], GRID * GRID, 1)]  # the whole image is a scale too
        zero += [
            harmonic_aggregation(class_prob(w, text), window_masks(k))
            for w, k in zip(e.windows, SCALES, strict=True)
        ]
        with np.errstate(divide="ignore"):
            zero_map = np.nan_to_num(len(zero) / sum(1 / z for z in zero), posinf=0.0)
        if refs is None:
            return image_p, zero_map
        few = [association(e.patches, refs.patches.reshape(-1, refs.patches.shape[-1]))]
        few += [
            harmonic_aggregation(association(w, rw.reshape(-1, rw.shape[-1])), window_masks(k))
            for w, rw, k in zip(e.windows, refs.windows, SCALES, strict=True)
        ]
        few_map = np.mean(few, axis=0)
        return (image_p + few_map.max(1)) / 2, (zero_map + few_map) / 2

    def score(self, images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Image scores (N,) and anomaly maps (N, MAP_SIZE, MAP_SIZE)."""
        scores, maps = self._scores(embed(images), self.refs)
        maps = resize_bilinear(maps.reshape(-1, GRID, GRID), (MAP_SIZE, MAP_SIZE), axes=(1, 2))
        return scores, maps.astype(np.float32)

    def predict(self, image: np.ndarray) -> AnomalyResult:
        s, m = self.score([image])
        score = float(s[0])
        # threshold maps to 0.5 in the heatmap, as PatchCore's
        heatmap = np.clip(m[0] / (2 * max(self.threshold, 1e-6)), 0, 1).astype(np.float32)
        return AnomalyResult(score=score, heatmap=heatmap, is_defect=score >= self.threshold)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        refs = self.refs or Embeds(*(np.zeros((0, 1), np.float32),) * 2, (np.zeros((0, 1)),) * 2)
        tmp = path / "winclip.tmp.npz"
        np.savez(
            tmp,
            threshold=self.threshold,
            ref_scores=self.ref_scores,
            image=refs.image,
            patches=refs.patches,
            **{f"windows{k}": w for k, w in zip(SCALES, refs.windows, strict=True)},
        )
        tmp.replace(path / "winclip.npz")

    def load(self, path: Path) -> None:
        with np.load(path / "winclip.npz") as d:
            self.threshold = self._fit_threshold = float(d["threshold"])  # saved right after fit
            self.ref_scores = d["ref_scores"]
            refs = Embeds(d["image"], d["patches"], tuple(d[f"windows{k}"] for k in SCALES))
        self.refs = refs if len(refs.image) else None
