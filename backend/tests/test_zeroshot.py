import numpy as np
import pytest

from app.ml import zeroshot
from app.ml.zeroshot import GRID, ZeroShotDetector, harmonic_aggregation, window_masks
from tests.conftest import FakeClip


@pytest.fixture(autouse=True)
def fake_clip(monkeypatch):
    # these check the scoring code; real CLIP quality is measured on MVTec by notebook 03
    # (CLIP barely tells these synthetic colour blocks apart, defect or not)
    clip = FakeClip()
    monkeypatch.setattr(zeroshot, "get_clip", lambda: clip)


rng = np.random.default_rng(0)
BASE = np.kron(rng.integers(60, 200, (8, 8, 3)), np.ones((30, 30, 1))).astype(np.uint8)  # 240px


def _good(seed: int) -> np.ndarray:
    jitter = np.kron(np.random.default_rng(seed).normal(0, 3, (8, 8, 3)), np.ones((30, 30, 1)))
    return np.clip(BASE + jitter, 0, 255).astype(np.uint8)


def _defect(seed: int) -> np.ndarray:
    img = _good(seed)
    img[80:160, 80:160] = 255 - img[80:160, 80:160]
    return img


def test_windows_and_harmonic_aggregation_match_brute_force():
    m2, m3 = window_masks(2), window_masks(3)
    assert m2.shape == ((GRID - 1) ** 2, 4) and m3.shape == ((GRID - 2) ** 2, 9)
    assert m2[0].tolist() == [0, 1, GRID, GRID + 1]

    scores = rng.uniform(0.1, 1, (2, len(m3))).astype(np.float32)
    got = harmonic_aggregation(scores, m3)
    for p in (0, 7, GRID * GRID - 1):  # corner, edge, last patch
        covering = [w for w, m in enumerate(m3) if p in m]
        want = len(covering) / (1 / scores[:, covering]).sum(1)
        assert np.allclose(got[:, p], want, rtol=1e-5)
    assert harmonic_aggregation(np.zeros((1, len(m3)), np.float32), m3).max() == 0  # no inf/nan


def test_zero_shot_runs_without_photos(tmp_path):
    det = ZeroShotDetector()
    det.fit([])
    r = det.predict(_good(1))
    assert 0 <= r.score <= 1 and r.heatmap.shape == (256, 256) and len(det.ref_scores) == 0
    det.save(tmp_path)
    loaded = ZeroShotDetector()
    loaded.load(tmp_path)
    assert loaded.refs is None and np.isclose(loaded.predict(_good(1)).score, r.score)


def test_few_shot_flags_defect_and_calibrates_from_leave_one_out(tmp_path):
    det = ZeroShotDetector()
    det.fit([_good(i) for i in range(4)])
    assert len(det.ref_scores) == 4 and det.threshold > det.ref_scores.max()
    good, bad = det.predict(_good(10)), det.predict(_defect(11))
    assert bad.score > good.score and bad.is_defect and not good.is_defect
    assert bad.heatmap[100:140, 100:140].mean() > bad.heatmap[:40, 200:].mean()  # where it is

    det.save(tmp_path)
    loaded = ZeroShotDetector()
    loaded.load(tmp_path)
    assert loaded.threshold == det.threshold
    assert np.allclose(loaded.predict(_defect(11)).heatmap, bad.heatmap)


def test_confirmed_false_alarm_does_not_lift_the_few_shot_threshold():
    photos = [_good(i) for i in range(3)] + [_defect(3)]  # last: a false alarm added from History
    lifted, kept = ZeroShotDetector(), ZeroShotDetector()
    lifted.fit(photos)
    kept.fit(photos, calibrate=[True, True, True, False])
    assert kept.threshold < kept.ref_scores[3] <= lifted.threshold
    assert kept.auto_threshold() == kept.threshold
