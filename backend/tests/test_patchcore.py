import numpy as np
import pytest

from app.ml.feature_extractor import avg_pool3, resize_bilinear
from app.ml.patchcore import PatchCoreDetector, outliers

rng = np.random.default_rng(0)
BASE = np.kron(rng.integers(60, 200, (8, 8, 3)), np.ones((16, 16, 1))).astype(np.uint8)  # 128px


def _good() -> np.ndarray:
    return np.clip(BASE + rng.normal(0, 3, BASE.shape), 0, 255).astype(np.uint8)


def _defect() -> np.ndarray:
    img = _good()
    img[40:70, 40:70] = 255 - img[40:70, 40:70]
    return img


def test_resize_and_pool_match_torch():
    x = np.arange(4, dtype=np.float32).reshape(1, 1, 1, 4)
    # torch: F.interpolate(x, size=(1, 8), mode='bilinear', align_corners=False)
    expected = [0, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3]
    assert np.allclose(resize_bilinear(x, (1, 8), axes=(2, 3)).ravel(), expected)
    ones = np.ones((1, 1, 3, 3), dtype=np.float32)
    # avg_pool2d(3, 1, 1) with count_include_pad=True: corner sees 4 of 9 cells
    assert np.isclose(avg_pool3(ones)[0, 0, 0, 0], 4 / 9)


def test_detects_synthetic_defect_and_roundtrips(tmp_path):
    det = PatchCoreDetector(max_patches=5000)
    det.fit([_good() for _ in range(10)])
    good, bad = _good(), _defect()

    r_good, r_bad = det.predict(good), det.predict(bad)
    assert not r_good.is_defect
    assert r_bad.is_defect and r_bad.score > 1.3 * det.threshold
    assert r_bad.heatmap.shape == (256, 256)
    assert 0 <= r_bad.heatmap.min() and r_bad.heatmap.max() <= 1
    # defect region is hotter than the rest
    assert r_bad.heatmap[80:140, 80:140].mean() > r_bad.heatmap[:40, 180:].mean()

    det.save(tmp_path)
    loaded = PatchCoreDetector()
    loaded.load(tmp_path)
    assert loaded.threshold == det.threshold
    assert np.allclose(loaded.predict(bad).heatmap, r_bad.heatmap)


@pytest.mark.parametrize("split", ["hold", "train"])
def test_leave_one_out_flags_defective_reference(split):
    n = 10
    order = np.random.default_rng(0).permutation(n)  # fit's split with seed 0, holdout 20%
    bad_at = int(order[0] if split == "hold" else order[5])
    images = [_defect() if i == bad_at else _good() for i in range(n)]
    det = PatchCoreDetector(max_patches=5000)
    det.fit(images)
    assert outliers(det.ref_scores).tolist() == [i == bad_at for i in range(n)]


def test_add_scores_new_photos_and_can_skip_them_for_the_threshold():
    det = PatchCoreDetector(max_patches=5000)
    det.fit([_good() for _ in range(8)])
    before, n_before = det.threshold, len(det.hold_scores)
    det.add([_good(), _defect()], calibrate=[True, False])  # e.g. a confirmed false alarm
    assert det.ref_scores[1] > det.threshold > det.ref_scores[0]  # scored before joining the bank
    assert len(det.hold_scores) == n_before + 1 and det.threshold < 1.5 * before  # + the good one


def test_add_grows_bank_and_reports_progress(tmp_path):
    det = PatchCoreDetector(max_patches=5000)
    seen: list[float] = []
    det.fit([_good() for _ in range(6)], progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0
    n_bank, n_hold = len(det.bank), len(det.hold_scores)

    det.add([_good() for _ in range(4)])
    assert len(det.bank) > n_bank and len(det.hold_scores) == n_hold + 4
    assert not det.predict(_good()).is_defect and det.predict(_defect()).is_defect

    det.save(tmp_path)
    det.save(tmp_path)  # overwrite in place (atomic replace) works
    loaded = PatchCoreDetector()
    loaded.load(tmp_path)
    assert np.array_equal(loaded.hold_scores, det.hold_scores)


def test_threshold_uses_every_photo_and_ignores_a_defective_one():
    goods = [_good() for _ in range(9)]
    clean, dirty = PatchCoreDetector(max_patches=5000), PatchCoreDetector(max_patches=5000)
    clean.fit(goods)
    dirty.fit(goods + [_defect()])  # a defect slipped into the "good" photos
    assert len(clean.hold_scores) == 9  # leave-one-out scores of all photos, not ~2 hold-outs
    assert len(dirty.hold_scores) == 9  # the defect is an outlier: kept out of the threshold
    assert dirty.threshold < 1.5 * clean.threshold
