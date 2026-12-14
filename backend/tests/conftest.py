import numpy as np
import pytest
from PIL import Image

from app.core.config import settings
from app.ml import feature_extractor, zeroshot


def _fake_extractor(images: list[np.ndarray]) -> np.ndarray:
    """Pixel 'features' (B,32,32,3) so PatchCore logic is tested without the 99 MB ONNX."""
    return np.stack(
        [np.asarray(Image.fromarray(i).resize((32, 32)), dtype=np.float32) / 255 for i in images]
    )


class FakeClip:
    """Stands in for the two WinCLIP ONNX graphs: a token is a fixed random projection of its
    patch's mean colour (plus a position code), and 'encoding' averages the sequence. Enough
    for the real window gathering / scoring code to separate a defect from good copies."""

    WIDTH, DIM = 32, 16

    def __init__(self) -> None:
        g = np.random.default_rng(0)
        self.colour = g.normal(size=(3, self.WIDTH)).astype(np.float32)
        self.pos = 0.1 * g.normal(size=(1 + zeroshot.GRID**2, self.WIDTH)).astype(np.float32)
        self.proj = g.normal(size=(self.WIDTH, self.DIM)).astype(np.float32)
        self.text = zeroshot._unit(g.normal(size=(2, self.DIM)).astype(np.float32))

    def tokens(self, x: np.ndarray) -> np.ndarray:
        b, p = len(x), zeroshot.PATCH
        # centred: all-positive colours would point the same way and look alike under cosine
        patches = x.reshape(b, 3, zeroshot.GRID, p, zeroshot.GRID, p).mean((3, 5)) - 0.5
        t = patches.reshape(b, 3, -1).transpose(0, 2, 1) @ self.colour
        return np.concatenate([np.zeros((b, 1, self.WIDTH), np.float32), t], 1) + self.pos

    def encode(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return t.mean(1) @ self.proj, t[:, 1:]


@pytest.fixture(autouse=True)
def extractor(monkeypatch):
    # shortcut: CI has no ONNX (git-ignored) -> fake features; real backbone used when present
    if not settings.backbone_path.exists():
        monkeypatch.setattr(feature_extractor, "get_extractor", lambda: _fake_extractor)
    if not (settings.zeroshot_dir / "winclip_encode.onnx").exists():
        clip = FakeClip()
        monkeypatch.setattr(zeroshot, "get_clip", lambda: clip)
