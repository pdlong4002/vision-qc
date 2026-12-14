"""Find the single product on a plain background and crop a padded square around it.

No training: background colour = median of the image border; pixels far from it are the
product (Otsu threshold on the colour distance), cleaned with morphology, largest blob wins.
Runs on a ~256 px copy, so it costs a few ms per frame. Only for one product on a background
that differs clearly from it (turned on per product).
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

WORK_SIDE = 256  # segmentation resolution
PAD = 0.15  # margin around the product, fraction of its size
MIN_AREA = 0.01  # blob must cover >= 1% of the image ...
MAX_AREA = 0.85  # ... and not (almost) all of it
MIN_CONTRAST = 25.0  # mean colour distance product - background (0..441); rejects empty frames


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=128)
    p = hist / hist.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * edges[:-1])
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(edges[np.argmax(between)])


def find_product(image: np.ndarray) -> tuple[float, float, float, float] | None:
    """Square box (x0, y0, x1, y1) normalised to the image size; may extend past 0..1.
    None when no product stands out from the background."""
    h, w = image.shape[:2]
    scale = WORK_SIDE / max(h, w)
    small = np.asarray(
        Image.fromarray(image).resize((max(1, round(w * scale)), max(1, round(h * scale)))),
        dtype=np.float32,
    )
    small = ndimage.gaussian_filter(small, sigma=(1.5, 1.5, 0))  # tame textured backgrounds
    border = np.concatenate(
        [
            small[:3].reshape(-1, 3),
            small[-3:].reshape(-1, 3),
            small[:, :3].reshape(-1, 3),
            small[:, -3:].reshape(-1, 3),
        ]
    )
    dist = np.linalg.norm(small - np.median(border, axis=0), axis=2)

    mask = dist > _otsu(dist)
    mask = ndimage.binary_opening(mask, iterations=2)
    mask = ndimage.binary_closing(mask, iterations=3)
    labels, n = ndimage.label(mask)
    if n == 0:
        return None
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    blob = labels == (int(np.argmax(sizes)) + 1)
    area = blob.mean()
    if not MIN_AREA <= area <= MAX_AREA or dist[blob].mean() - dist[~blob].mean() < MIN_CONTRAST:
        return None

    ys, xs = np.nonzero(blob)
    sh, sw = small.shape[:2]
    cx, cy = (xs.min() + xs.max() + 1) / 2 / sw, (ys.min() + ys.max() + 1) / 2 / sh
    side_px = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * (1 + 2 * PAD)
    hw, hh = side_px / sw / 2, side_px / sh / 2  # half side, in each axis' units
    # slide the square back inside the picture when it fits: real background beats a flat
    # fill, which PatchCore would flag (measured on cashew: false alarms 23% -> see EXPERIMENTS)
    cx = min(max(cx, hw), 1 - hw) if hw <= 0.5 else cx
    cy = min(max(cy, hh), 1 - hh) if hh <= 0.5 else cy
    return (cx - hw, cy - hh, cx + hw, cy + hh)


def crop_box(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """Cut the (square) box out of the image; parts outside it are filled with the border colour."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = (round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h))
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    out = np.empty((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    out[:] = np.median(border, axis=0).astype(np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = image[sy0:sy1, sx0:sx1]
    return out
