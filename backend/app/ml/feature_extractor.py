"""WideResNet50 layer2+layer3 patch features on CPU via onnxruntime.

Ports `embed()` from notebooks/make_notebook.py: avg-pool 3x3 (zero pad, /9) on both layers,
layer3 bilinear-upsampled (align_corners=False) to layer2 size, concatenated on channels.
The ONNX model already contains ImageNet normalization: input is RGB NCHW float32 in [0, 1].
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from app.core.config import settings

SIZE = 256


def resize_bilinear(x: np.ndarray, out_hw: tuple[int, int], axes: tuple[int, int]) -> np.ndarray:
    """Same as torch F.interpolate(mode='bilinear', align_corners=False) on the given axes."""
    for axis, n_out in zip(axes, out_hw, strict=True):
        n_in = x.shape[axis]
        if n_in == n_out:
            continue
        src = np.maximum((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0)
        i0 = np.floor(src).astype(np.int64)
        i1 = np.minimum(i0 + 1, n_in - 1)
        shape = [1] * x.ndim
        shape[axis] = -1
        w = (src - i0).astype(np.float32).reshape(shape)
        x = np.take(x, i0, axis) * (1 - w) + np.take(x, i1, axis) * w
    return x


def avg_pool3(x: np.ndarray) -> np.ndarray:
    """torch F.avg_pool2d(x, 3, 1, 1) (zero pad, always /9) on NCHW."""
    p = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    h, w = x.shape[-2:]
    out = sum(p[..., i : i + h, j : j + w] for i in range(3) for j in range(3))
    return out / 9


def preprocess(image: np.ndarray) -> np.ndarray:
    """RGB uint8 HxWx3 -> 3xSIZExSIZE float32 in [0, 1]."""
    img = Image.fromarray(image).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0


class FeatureExtractor:
    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort  # heavy, optional [ml] extra

        opts = ort.SessionOptions()
        # ORT threads busy-wait after run() by default and starve the numpy kNN that follows
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(onnx_path), opts, providers=["CPUExecutionProvider"]
        )

    def __call__(self, images: list[np.ndarray]) -> np.ndarray:
        """RGB uint8 images -> B,h,w,C patch features (h=w=32, C=1536)."""
        x = np.stack([preprocess(img) for img in images])
        f2, f3 = self.session.run(["layer2", "layer3"], {"image": x})
        f2, f3 = avg_pool3(f2), avg_pool3(f3)
        f3 = resize_bilinear(f3, f2.shape[-2:], axes=(2, 3))
        return np.ascontiguousarray(np.concatenate([f2, f3], axis=1).transpose(0, 2, 3, 1))


@lru_cache
def get_extractor() -> FeatureExtractor:
    return FeatureExtractor(settings.backbone_path)
