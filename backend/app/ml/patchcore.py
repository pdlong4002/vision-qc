"""PatchCore on CPU (numpy). Ports the algorithm in notebooks/make_notebook.py:
greedy k-center coreset (10%, random projection 128-d) over locally-aware patch features,
exact L2 nearest-neighbour distance, bilinear upsample, gaussian sigma=4, image score = max.

CPU change vs. notebook: patches are randomly subsampled (per image, while embedding) to at most
`max_patches` candidates before the greedy step; k is still `ratio` of the *total* patch count,
capped at `max_bank` so 1-image kNN stays < 1 s (bottle: 10% -> 21k bank = 1.2 s/img, 4.3k = 0.4 s,
same AUROC; docs/EXPERIMENTS.md Run 4).

Incremental `add()`: new images are first scored against the current bank (true hold-out scores ->
threshold update), then greedy coreset is re-run on (current bank + new candidates), so old images
need no re-extraction.

Reference vetting: after `fit`/`add`, `ref_scores[i]` is the image score of input photo i against a
bank that never saw it (hold-out and new photos: as is; bank photos: their own patches masked out).
A defective "good" photo scores high there; on the full bank its defect patches would match
themselves (greedy k-center keeps outliers) and hide it.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from app.ml import feature_extractor
from app.ml.base import AnomalyDetector, AnomalyResult
from app.ml.feature_extractor import SIZE, resize_bilinear

Progress = Callable[[float], None]  # fraction done in [0, 1]


def _noop(_: float) -> None:
    pass


def greedy_coreset(
    feats: np.ndarray,
    k: int,
    rng: np.random.Generator,
    proj_dim: int = 128,
    progress: Progress = _noop,
):
    """Indices of k points chosen by greedy k-center on a random projection."""
    proj = rng.standard_normal((feats.shape[1], proj_dim), dtype=np.float32) / proj_dim**0.5
    z = feats @ proj
    zz = np.einsum("ij,ij->i", z, z)
    idx = [int(rng.integers(len(z)))]
    min_d = np.full(len(z), np.inf, dtype=np.float32)
    for it in range(k):
        if it % 256 == 0:
            progress(it / k)
        c = z[idx[-1]]
        np.minimum(min_d, zz - 2 * (z @ c) + c @ c, out=min_d)  # squared L2, same argmax
        idx.append(int(np.argmax(min_d)))
    return np.array(idx[:k])


def outliers(scores: np.ndarray, z: float = 3.5, min_count: int = 5) -> np.ndarray:
    """Mask of scores far above the rest (robust z-score: median + z * 1.4826 * MAD), and at
    least 1.5x the median. The floor keeps near-identical photos (MAD ~ 0) from flagging noise;
    real good photos reach ~1.3x the median, MVTec bottle defects 1.8x+ (docs/EXPERIMENTS.md).
    """
    scores = np.asarray(scores, dtype=float)
    if len(scores) < min_count:
        return np.zeros(len(scores), bool)
    med = np.median(scores)
    mad = 1.4826 * np.median(np.abs(scores - med))
    return scores > med + max(z * mad, 0.5 * med)


class PatchCoreDetector(AnomalyDetector):
    name = "patchcore"

    def __init__(
        self,
        threshold: float = 0.5,
        ratio: float = 0.1,
        max_patches: int = 60_000,
        max_bank: int = 5_000,
        holdout: float = 0.2,
        n_std: float = 3.0,
        batch_size: int = 8,
        seed: int = 0,
    ) -> None:
        super().__init__(threshold)
        self.ratio, self.max_patches, self.max_bank = ratio, max_patches, max_bank
        self.batch_size = batch_size
        self.holdout, self.n_std, self.seed = holdout, n_std, seed
        self.bank: np.ndarray | None = None
        self.hold_scores = np.zeros(0, dtype=np.float32)  # good-image scores the bank never saw
        self.ref_scores = np.zeros(0, dtype=np.float32)  # leave-one-out score per fit/add input

    def _batches(self, images: list[np.ndarray]):
        extract = feature_extractor.get_extractor()
        for i in range(0, len(images), self.batch_size):
            yield extract(images[i : i + self.batch_size])

    def fit(
        self,
        good_images: list[np.ndarray],
        progress: Progress = _noop,
        calibrate: list[bool] | None = None,
    ) -> None:
        """Build the bank; threshold = mean + n_std * std of the good photos' leave-one-out scores
        (hold-outs: their plain score; only images with `calibrate[i]` True, minus outliers).

        q99 of a few hold-outs is ~their max and gave up to 55% false alarms with 20 bottle images;
        mean+3std gave <= 10% (0% with >= 50 images) at 100% recall (docs/EXPERIMENTS.md Run 4).
        Progress: extraction 0-50%, coreset 50-75%, vetting 75-90%, hold-out scoring 90-100%.
        """
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(good_images))
        n = len(good_images)
        n_hold = max(1, int(n * self.holdout)) if self.holdout > 0 and n > 1 else 0
        train = [good_images[i] for i in order[n_hold:]]
        hold = [good_images[i] for i in order[:n_hold]]

        cand, total, _, owner = self._candidates(train, rng, lambda f: progress(0.5 * f))
        k = min(len(cand), self.max_bank, max(1, int(total * self.ratio)))
        idx = greedy_coreset(cand, k, rng, progress=lambda f: progress(0.5 + 0.25 * f))
        self._set_bank(cand[idx])
        self.ref_scores = np.zeros(n, dtype=np.float32)
        # second extraction pass: full patch grid, so the scale matches hold-out scores
        self.ref_scores[order[n_hold:]] = self._loo_scores(
            train, owner[idx], lambda f: progress(0.75 + 0.15 * f)
        )
        if hold:
            self.ref_scores[order[:n_hold]] = self.score(hold)[0]
        if n >= 2:
            # threshold from every photo's leave-one-out score, not just the few hold-outs: same
            # recall, 2-3x fewer false alarms and a far steadier threshold (EXPERIMENTS Run 10).
            # Suspect (defective-looking) photos and confirmed false alarms are left out.
            keep = np.ones(n, bool) if calibrate is None else np.asarray(calibrate, bool)
            keep &= ~outliers(self.ref_scores)
            self.hold_scores = self.ref_scores[keep] if keep.any() else self.ref_scores
            self._update_threshold()
        progress(1.0)

    def add(
        self,
        images: list[np.ndarray],
        progress: Progress = _noop,
        calibrate: list[bool] | None = None,
    ) -> None:
        """Grow the bank with new good images without re-extracting the old ones.

        `calibrate[i]` False keeps image i's score out of the threshold (e.g. a confirmed false
        alarm: it scored above the threshold by definition and would inflate mean + 3 std).
        """
        if self.bank is None:
            raise RuntimeError("Detector not fitted")
        rng = np.random.default_rng(self.seed + len(self.bank))
        cand, total, new_scores, _ = self._candidates(
            images, rng, lambda f: progress(0.6 * f), score=True
        )
        union = np.concatenate([self.bank, cand])
        k = min(len(union), self.max_bank, len(self.bank) + max(1, int(total * self.ratio)))
        idx = greedy_coreset(union, k, rng, progress=lambda f: progress(0.6 + 0.4 * f))
        self._set_bank(union[idx])
        self.ref_scores = new_scores
        keep = np.ones(len(images), bool) if calibrate is None else np.asarray(calibrate, bool)
        self.hold_scores = np.concatenate([self.hold_scores, new_scores[keep]])
        self._update_threshold()
        progress(1.0)

    def _loo_scores(self, images, bank_owner: np.ndarray, progress: Progress) -> np.ndarray:
        """Image score of each bank photo with its own bank patches masked out."""
        out = []
        for e in self._batches(images):
            for f in e:
                own = bank_owner == len(out)
                # a lone training photo owns the whole bank: nothing else to compare with
                out.append(self._score_feats(f[None], None if own.all() else own)[0][0])
            progress(len(out) / len(images))
        return np.array(out, dtype=np.float32)

    def _candidates(self, images, rng, progress: Progress, score: bool = False):
        """Random per-image patch subsample (<= max_patches total); optionally also image scores
        against the current bank, from the same single feature extraction. Also returns the
        input index that owns each candidate."""
        per_img, chunks, total, scores = None, [], 0, []
        for i, e in enumerate(self._batches(images)):
            if score:
                scores.append(self._score_feats(e)[0])
            p = e.reshape(len(e), -1, e.shape[-1])  # B, h*w, C
            total += p.shape[0] * p.shape[1]
            if per_img is None:
                per_img = min(p.shape[1], -(-self.max_patches // len(images)))
            for f in p:
                chunks.append(f[rng.choice(len(f), per_img, replace=False)])
            progress(min(1.0, (i + 1) * self.batch_size / len(images)))
        new_scores = np.concatenate(scores) if scores else np.zeros(0, dtype=np.float32)
        owner = np.repeat(np.arange(len(images)), per_img)
        return np.concatenate(chunks), total, new_scores, owner

    def auto_threshold(self) -> float | None:
        """mean + n_std * std of the held-out good scores (None: no hold-out)."""
        h = self.hold_scores
        if not len(h):
            return None
        std = h.std(ddof=1) if len(h) > 1 else 0.0
        return float(h.mean() + self.n_std * std)

    def _update_threshold(self) -> None:
        t = self.auto_threshold()
        if t is not None:
            self.threshold = t

    def _set_bank(self, bank: np.ndarray) -> None:
        self.bank = np.ascontiguousarray(bank, dtype=np.float32)
        self._bank_sq = np.einsum("ij,ij->i", self.bank, self.bank)

    def _nn_dist(
        self, q: np.ndarray, exclude: np.ndarray | None = None, chunk: int = 2048
    ) -> np.ndarray:
        """Distance of each query patch to its nearest bank patch, skipping `exclude`d ones."""
        out = np.empty(len(q), dtype=np.float32)
        for i in range(0, len(q), chunk):
            qq = q[i : i + chunk]
            s = qq @ self.bank.T
            s *= -2  # in place: avoid extra (chunk x bank) temporaries
            s += self._bank_sq
            if exclude is not None:
                s[:, exclude] = np.inf
            d2 = s.min(1) + np.einsum("ij,ij->i", qq, qq)
            out[i : i + chunk] = np.sqrt(np.maximum(d2, 0))
        return out

    def score(self, images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Image scores (N,) and smoothed anomaly maps (N, SIZE, SIZE), as in the notebook."""
        if self.bank is None:
            raise RuntimeError("Detector not fitted")
        scores, maps = zip(*(self._score_feats(e) for e in self._batches(images)), strict=True)
        return np.concatenate(scores), np.concatenate(maps)

    def _score_feats(
        self, e: np.ndarray, exclude: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        b, h, w, c = e.shape
        d = self._nn_dist(e.reshape(-1, c), exclude).reshape(b, h, w)
        m = resize_bilinear(d, (SIZE, SIZE), axes=(1, 2))
        m = gaussian_filter(m, sigma=(0, 4, 4))
        return m.reshape(b, -1).max(1), m

    def predict(self, image: np.ndarray) -> AnomalyResult:
        s, m = self.score([image])
        score = float(s[0])
        # threshold maps to 0.5 in the heatmap; guard threshold ~0 (e.g. identical good images)
        heatmap = np.clip(m[0] / (2 * max(self.threshold, 1e-6)), 0, 1).astype(np.float32)
        return AnomalyResult(score=score, heatmap=heatmap, is_defect=score >= self.threshold)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        tmp = path / "patchcore.tmp.npz"  # write then rename: a crash never leaves a broken bank
        np.savez(
            tmp,
            bank=self.bank,
            threshold=self.threshold,
            hold_scores=self.hold_scores,
        )
        tmp.replace(path / "patchcore.npz")

    def load(self, path: Path) -> None:
        with np.load(path / "patchcore.npz") as data:  # close it: Windows can't replace open files
            self._set_bank(data["bank"])
            self.threshold = float(data["threshold"])
            self.hold_scores = data["hold_scores"]
