import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlmodel import select

from app.core.config import settings
from app.db import Inspection, ReferenceImage
from app.main import app
from app.ml import zeroshot
from app.ml.zeroshot import get_clip as REAL_GET_CLIP
from app.services.product_service import product_service


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "models_dir", tmp_path / "models")
    monkeypatch.setattr(settings, "min_good_images", 3)
    with TestClient(app) as c:  # runs lifespan -> opens a fresh DB in tmp_path
        yield c


def _png(color: int, defect: bool = False) -> bytes:
    arr = np.full((64, 64, 3), color, dtype=np.uint8)
    if defect:
        arr[20:40, 20:40] = 255 - color
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _wait_build(client, pid: str, timeout: float = 120) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/products/{pid}/build").json()
        if job["status"] != "building":
            return job
        time.sleep(0.05)
    raise AssertionError("build did not finish")


def _upload(client, pid: str, n: int, color: int = 100) -> dict:
    files = [("files", (f"g{i}.png", _png(color), "image/png")) for i in range(n)]
    return client.post(f"/api/products/{pid}/good-images", files=files).json()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_add_product_build_and_inspect(client):
    pid = client.post("/api/products", json={"name": "bottle cap"}).json()["id"]

    files = [("files", (f"g{i}.png", _png(100), "image/png")) for i in range(3)]
    r = client.post(f"/api/products/{pid}/good-images", files=files)
    assert r.json()["num_good_images"] == 3

    assert client.get(f"/api/products/{pid}/build").status_code == 404  # no build yet
    r = client.post(f"/api/products/{pid}/build")
    assert r.status_code == 202 and r.json()["status"] == "building"
    job = _wait_build(client, pid)
    assert job["status"] == "ready" and job["progress"] == 1.0 and job["mode"] == "full"
    assert job["num_images"] == 3
    assert client.get(f"/api/products/{pid}").json()["status"] == "ready"

    good = client.post(f"/api/inspect/{pid}", files={"file": ("ok.png", _png(100), "image/png")})
    bad = client.post(
        f"/api/inspect/{pid}", files={"file": ("bad.png", _png(100, defect=True), "image/png")}
    )
    assert good.json()["score"] < bad.json()["score"]
    assert bad.json()["heatmap_png_base64"]

    # restart: state comes back from SQLite + disk, detector reloads lazily
    product_service.open()
    p = client.get(f"/api/products/{pid}").json()
    assert p["status"] == "ready" and p["num_good_images"] == 3
    again = client.post(f"/api/inspect/{pid}", files={"file": ("ok.png", _png(100), "image/png")})
    assert again.json()["score"] == pytest.approx(good.json()["score"])
    with product_service._session() as s:
        assert len(s.exec(select(Inspection)).all()) == 3
        paths = s.exec(select(ReferenceImage.path)).all()
    assert all((settings.data_dir / p).is_file() for p in paths)


def test_upload_strips_client_directories(client):
    pid = client.post("/api/products", json={"name": "x"}).json()["id"]
    files = [("files", ("../../evil.png", _png(1), "image/png"))]
    client.post(f"/api/products/{pid}/good-images", files=files)
    with product_service._session() as s:
        (row,) = s.exec(select(ReferenceImage)).all()
    assert row.filename == "evil.png"
    assert (settings.data_dir / row.path).parent == settings.data_dir / "products" / pid / "good"


def test_restart_marks_interrupted_build_failed(client):
    pid = client.post("/api/products", json={"name": "x"}).json()["id"]
    product_service.start_build(pid)  # build thread never ran
    product_service.open()
    p = client.get(f"/api/products/{pid}").json()
    assert p["status"] == "failed" and "restart" in p["error"]


def test_incremental_build_and_manual_threshold(client):
    pid = client.post("/api/products", json={"name": "x"}).json()["id"]
    _upload(client, pid, 3)
    client.post(f"/api/products/{pid}/build")
    _wait_build(client, pid)

    assert _upload(client, pid, 2)["num_good_images"] == 5
    client.post(f"/api/products/{pid}/build")
    job = _wait_build(client, pid)
    assert job["status"] == "ready" and job["mode"] == "incremental" and job["num_images"] == 2

    client.post(f"/api/products/{pid}/build?full=true")
    job = _wait_build(client, pid)
    assert job["mode"] == "full" and job["num_images"] == 5

    # manual threshold drives is_defect and survives in the DB
    assert client.patch(f"/api/products/{pid}", json={"threshold": 1e9}).json()["threshold"] == 1e9
    bad = client.post(
        f"/api/inspect/{pid}", files={"file": ("b.png", _png(100, True), "image/png")}
    )
    assert bad.json()["is_defect"] is False and bad.json()["threshold"] == 1e9
    assert client.patch(f"/api/products/{pid}", json={"threshold": 0}).status_code == 422


def test_history_reference_list_and_image_files(client):
    pid = client.post("/api/products", json={"name": "x"}).json()["id"]
    assert _upload(client, pid, 3)["num_new_images"] == 3
    refs = client.get(f"/api/products/{pid}/good-images").json()
    assert len(refs) == 3 and not any(r["in_model"] for r in refs)

    client.post(f"/api/products/{pid}/build")
    _wait_build(client, pid)
    assert client.get(f"/api/products/{pid}").json()["num_new_images"] == 0
    assert all(r["in_model"] for r in client.get(f"/api/products/{pid}/good-images").json())

    good, bad = _png(100), _png(100, defect=True)
    client.post(f"/api/inspect/{pid}", files={"file": ("a.png", good, "image/png")})
    client.post(f"/api/inspect/{pid}", files={"file": ("b.png", bad, "image/png")})
    hist = client.get(f"/api/products/{pid}/inspections").json()
    assert [h["score"] for h in hist] == sorted((h["score"] for h in hist), reverse=True)
    assert hist[0]["id"] > hist[1]["id"]  # newest first
    assert len(client.get(f"/api/products/{pid}/inspections?limit=1").json()) == 1

    assert client.get(f"/api/images/inspection/{hist[0]['id']}").content == bad
    assert client.get(f"/api/images/reference/{refs[0]['id']}").status_code == 200
    assert client.get("/api/images/inspection/9999").status_code == 404
    assert client.get("/api/images/secrets/1").status_code == 422


def test_video_frames_scoring_and_preview_without_history(client):
    pid = client.post("/api/products", json={"name": "x"}).json()["id"]
    _upload(client, pid, 3)
    client.post(f"/api/products/{pid}/build")
    _wait_build(client, pid)

    frames = [_png(100), _png(100, defect=True), _png(100)]
    files = [("files", (f"f{i}.png", f, "image/png")) for i, f in enumerate(frames)]
    r = client.post(f"/api/inspect/{pid}/frames", files=files).json()
    assert len(r["scores"]) == 3 and r["scores"][1] == max(r["scores"])
    assert r["threshold"] == client.get(f"/api/products/{pid}").json()["threshold"]

    # preview of one frame with heatmap, not saved
    prev = client.post(
        f"/api/inspect/{pid}?save=false", files={"file": ("f1.png", frames[1], "image/png")}
    ).json()
    assert prev["score"] == pytest.approx(r["scores"][1], rel=1e-5) and prev["heatmap_png_base64"]
    assert client.get(f"/api/products/{pid}/inspections").json() == []

    too_many = [("files", (f"f{i}.png", frames[0], "image/png")) for i in range(33)]
    assert client.post(f"/api/inspect/{pid}/frames", files=too_many).status_code == 413
    bad = [("files", ("x.png", b"not an image", "image/png"))]
    assert client.post(f"/api/inspect/{pid}/frames", files=bad).status_code == 400
    one_bad = {"file": ("x.png", b"not an image", "image/png")}
    assert client.post(f"/api/inspect/{pid}", files=one_bad).status_code == 400


def _scene_png(cx: int, cy: int, hole: bool = False, seed: int = 0) -> bytes:
    """One bright 'product' on a noisy dark background; `hole` = a dark defect on it."""
    g = np.random.default_rng(seed)
    img = g.normal(35, 10, (240, 320, 3)).clip(0, 255)
    yy, xx = np.mgrid[:240, :320]
    img[(xx - cx) ** 2 + (yy - cy) ** 2 < 45**2] = (220, 180, 120)
    if hole:
        img[(xx - cx - 10) ** 2 + (yy - cy + 10) ** 2 < 12**2] = (40, 30, 20)
    buf = io.BytesIO()
    Image.fromarray(img.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_auto_crop_product(client):
    pid = client.post("/api/products", json={"name": "nut", "auto_crop": True}).json()["id"]
    goods = [_scene_png(80 + 30 * i, 70 + 20 * i, seed=i) for i in range(6)]  # drifting position
    files = [("files", (f"g{i}.png", g, "image/png")) for i, g in enumerate(goods)]
    client.post(f"/api/products/{pid}/good-images", files=files)
    client.post(f"/api/products/{pid}/build")
    assert _wait_build(client, pid)["status"] == "ready"

    def inspect(data: bytes) -> dict:
        return client.post(
            f"/api/inspect/{pid}", files={"file": ("x.png", data, "image/png")}
        ).json()

    good, bad = inspect(_scene_png(250, 170, seed=9)), inspect(_scene_png(120, 160, True, seed=9))
    assert good["found"] and bad["found"] and len(good["crop_box"]) == 4
    assert good["score"] < bad["score"]
    empty = inspect(_scene_png(-500, -500, seed=3))  # background only
    assert empty["found"] is False and empty["heatmap_png_base64"] == ""
    assert len(client.get(f"/api/products/{pid}/inspections").json()) == 2  # empty not saved

    frames = [_scene_png(200, 120, seed=4), _scene_png(-500, -500, seed=5)]
    fs = [("files", (f"f{i}.png", f, "image/png")) for i, f in enumerate(frames)]
    r = client.post(f"/api/inspect/{pid}/frames", files=fs).json()
    assert r["found"] == [True, False] and r["scores"][1] == 0.0

    # turning auto-crop off discards the model: full rebuild required
    p = client.patch(f"/api/products/{pid}", json={"auto_crop": False}).json()
    assert p["status"] == "created" and p["auto_crop"] is False and p["num_new_images"] == 6
    client.post(f"/api/products/{pid}/build")
    assert _wait_build(client, pid)["mode"] == "full"


def test_auto_crop_build_fails_when_photos_show_no_product(client):
    pid = client.post("/api/products", json={"name": "nut", "auto_crop": True}).json()["id"]
    photos = [_scene_png(160, 120, seed=1)] + [_scene_png(-500, -500, seed=i) for i in range(3)]
    files = [("files", (f"g{i}.png", g, "image/png")) for i, g in enumerate(photos)]
    client.post(f"/api/products/{pid}/good-images", files=files)
    client.post(f"/api/products/{pid}/build")
    job = _wait_build(client, pid)
    assert job["status"] == "failed" and "No product found in 3 of 4" in job["error"]


def test_rename_and_cover_photo(client):
    a = client.post("/api/products", json={"name": "nut"}).json()["id"]
    b = client.post("/api/products", json={"name": "other"}).json()["id"]
    assert client.get(f"/api/products/{a}").json()["cover_image_id"] is None  # no photos yet
    _upload(client, a, 3)
    _upload(client, b, 1)
    refs = sorted(r["id"] for r in client.get(f"/api/products/{a}/good-images").json())
    assert client.get(f"/api/products/{a}").json()["cover_image_id"] == refs[0]  # default: first

    p = client.patch(f"/api/products/{a}", json={"name": "  Cashew A  ", "cover_image_id": refs[2]})
    assert p.json()["name"] == "Cashew A" and p.json()["cover_image_id"] == refs[2]
    other_ref = client.get(f"/api/products/{b}/good-images").json()[0]["id"]
    assert client.patch(f"/api/products/{a}", json={"cover_image_id": other_ref}).status_code == 400
    assert client.patch(f"/api/products/{a}", json={"name": "   "}).status_code == 422
    d = client.patch(f"/api/products/{a}", json={"description": " Lot 7, top camera "}).json()
    assert d["description"] == "Lot 7, top camera" and d["name"] == "Cashew A"
    assert (
        client.patch(f"/api/products/{a}", json={"description": ""}).json()["description"] is None
    )


def test_stats_and_delete(client):
    keep = client.post("/api/products", json={"name": "keep"}).json()["id"]
    pid = client.post("/api/products", json={"name": "gone"}).json()["id"]
    empty = client.get(f"/api/products/{pid}/stats").json()
    assert empty["total"] == 0 and empty["mean_score"] is None and empty["ok_hist"] == []

    _upload(client, pid, 3)
    _upload(client, keep, 1)
    client.post(f"/api/products/{pid}/build")
    _wait_build(client, pid)
    for data in (_png(100), _png(100), _png(100, defect=True)):
        client.post(f"/api/inspect/{pid}", files={"file": ("x.png", data, "image/png")})
    st = client.get(f"/api/products/{pid}/stats").json()
    assert st["total"] == 3 and sum(st["ok_hist"]) + sum(st["defect_hist"]) == 3
    assert len(st["bin_edges"]) == len(st["ok_hist"]) + 1 == 21

    assert client.delete(f"/api/products/{pid}").status_code == 204
    assert client.get(f"/api/products/{pid}").status_code == 404
    assert not (settings.data_dir / "products" / pid).exists()
    assert not (settings.models_dir / "products" / pid).exists()
    assert client.get(f"/api/products/{keep}").json()["num_good_images"] == 1  # untouched
    assert client.delete(f"/api/products/{pid}").status_code == 404


# --- Phase 3: reference vetting, feedback, drift, dashboard ---

BASE = np.kron(np.random.default_rng(0).integers(60, 200, (8, 8, 3)), np.ones((16, 16, 1))).astype(
    np.uint8
)  # 128px blocky texture


def _tex(seed: int, defect: bool = False, shift: int = 0) -> bytes:
    """A noisy copy of one 'product'; `defect` inverts a patch, `shift` brightens (lighting)."""
    # per-block jitter, not per-pixel noise: the fake extractor's pixel 'features' would turn
    # per-pixel noise into heavy-tailed scores that real backbone features don't have
    jitter = np.kron(np.random.default_rng(seed).normal(0, 4, (8, 8, 3)), np.ones((16, 16, 1)))
    arr = BASE + jitter + shift
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    if defect:
        arr[40:70, 40:70] = 255 - arr[40:70, 40:70]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _ready_tex_product(client, n: int = 10, bad: int | None = None) -> str:
    pid = client.post("/api/products", json={"name": "tex"}).json()["id"]
    files = [
        ("files", (f"{'bad' if i == bad else 'good'}{i}.png", _tex(i, i == bad), "image/png"))
        for i in range(n)
    ]
    client.post(f"/api/products/{pid}/good-images", files=files)
    client.post(f"/api/products/{pid}/build")
    assert _wait_build(client, pid)["status"] == "ready"
    return pid


def _inspect(client, pid: str, data: bytes) -> dict:
    return client.post(f"/api/inspect/{pid}", files={"file": ("x.png", data, "image/png")}).json()


def test_vetting_flags_only_the_defective_reference(client):
    pid = _ready_tex_product(client, bad=3)
    refs = client.get(f"/api/products/{pid}/good-images").json()
    assert all(r["vet_score"] is not None for r in refs)
    assert [r["filename"] for r in refs if r["suspect"]] == ["bad3.png"]

    # deleting a photo the model used drops the model: full build needed
    bad_id = next(r["id"] for r in refs if r["suspect"])
    p = client.delete(f"/api/products/{pid}/good-images/{bad_id}").json()
    assert p["status"] == "created" and p["num_good_images"] == 9 and p["num_new_images"] == 9
    assert client.delete(f"/api/products/{pid}/good-images/{bad_id}").status_code == 404
    client.post(f"/api/products/{pid}/build")
    assert _wait_build(client, pid)["mode"] == "full"
    assert not any(r["suspect"] for r in client.get(f"/api/products/{pid}/good-images").json())


def test_feedback_changes_later_results(client):
    pid = _ready_tex_product(client)
    flagged = _inspect(client, pid, _tex(50, defect=True))
    passed = _inspect(client, pid, _tex(0))  # a copy of a reference: below the threshold
    assert flagged["is_defect"] and not passed["is_defect"]
    hist = client.get(f"/api/products/{pid}/inspections").json()
    passed_id, flagged_id = hist[0]["id"], hist[1]["id"]

    def label(iid: int, value: str | None):
        return client.put(f"/api/products/{pid}/inspections/{iid}/feedback", json={"label": value})

    assert label(passed_id, "false_alarm").status_code == 400  # it passed: not an alarm
    assert label(9999, "missed").status_code == 404
    assert (
        client.post(f"/api/products/{pid}/inspections/{flagged_id}/to-reference").status_code
        == 400  # not labelled yet
    )

    # false alarm: the threshold moves above it, so the same photo now passes
    base = client.get(f"/api/products/{pid}").json()["threshold"]
    assert label(flagged_id, "false_alarm").json()["threshold"] > base
    assert label(flagged_id, None).json()["threshold"] == pytest.approx(base)  # undo reverts
    r = label(flagged_id, "false_alarm").json()
    fa_threshold = r["threshold"]
    assert r["inspection"]["feedback"] == "false_alarm" and r["threshold"] > flagged["score"]
    assert _inspect(client, pid, _tex(50, defect=True))["is_defect"] is False

    # missed defect below a false alarm: conflicting, defects win
    r = label(passed_id, "missed").json()
    assert r["threshold"] <= passed["score"] and r["note"]
    assert _inspect(client, pid, _tex(0))["is_defect"] is True
    r = label(passed_id, None).json()  # back to the false alarm alone
    assert r["inspection"]["feedback"] is None and r["note"] is None
    assert r["threshold"] == pytest.approx(fa_threshold)

    # the false-alarm photo becomes a reference; a build keeps the label's effect
    to_ref = f"/api/products/{pid}/inspections/{flagged_id}/to-reference"
    assert client.post(to_ref).json()["num_new_images"] == 1
    assert client.post(to_ref).status_code == 400  # already added
    added = [r for r in client.get(f"/api/products/{pid}/good-images").json() if r["from_history"]]
    assert len(added) == 1
    hist = client.get(f"/api/products/{pid}/inspections").json()
    assert next(h for h in hist if h["id"] == flagged_id)["added_to_references"]
    client.post(f"/api/products/{pid}/build")
    assert _wait_build(client, pid)["mode"] == "incremental"
    assert _inspect(client, pid, _tex(50, defect=True))["is_defect"] is False
    refs = client.get(f"/api/products/{pid}/good-images").json()
    (added,) = [r for r in refs if r["from_history"]]
    assert added["vet_score"] is not None and not added["suspect"]  # high by definition: exempt


def test_calibrated_threshold_rules():
    from app.services.product_service import calibrated_threshold

    assert calibrated_threshold(1.0, [], []) == (1.0, None)
    assert calibrated_threshold(1.0, [2.0], [])[0] > 2.0  # false alarm now passes
    assert calibrated_threshold(1.0, [0.5], [])[0] == 1.0  # already passes: unchanged
    assert calibrated_threshold(1.0, [], [0.8])[0] <= 0.8  # missed defect now caught
    t, note = calibrated_threshold(1.0, [0.90], [0.91])  # margins overlap: split the gap
    assert 0.90 < t <= 0.91 and note is None
    t, note = calibrated_threshold(1.0, [2.0], [1.5])  # conflict: catch the defect
    assert t == 1.5 and note


def test_drift_daily_stats_and_defect_map(client):
    pid = _ready_tex_product(client)
    st = client.get(f"/api/products/{pid}/stats").json()
    assert st["drift"]["status"] == "not_enough_data" and st["daily"] == []
    empty = client.get(f"/api/products/{pid}/defect-map").json()
    assert empty["count"] == 0 and empty["png_base64"] == ""

    for i in range(10):
        _inspect(client, pid, _tex(100 + i))
    st = client.get(f"/api/products/{pid}/stats?tz_offset_minutes=420").json()
    assert st["drift"]["status"] == "ok" and st["drift"]["recent"] == 10
    (day,) = st["daily"]
    assert day["total"] == 10 and day["defects"] == st["defects"]

    for i in range(10):  # a run of real defects is not drift
        _inspect(client, pid, _tex(150 + i, defect=True))
    assert client.get(f"/api/products/{pid}/stats").json()["drift"]["status"] == "ok"

    for i in range(40):  # lighting changed: every photo scores higher
        _inspect(client, pid, _tex(200 + i, shift=90))
    st = client.get(f"/api/products/{pid}/stats").json()
    assert st["drift"]["status"] == "drift" and st["drift"]["recent"] == 50  # window
    assert st["drift"]["recent_low"] > st["drift"]["alert_above"]

    m = client.get(f"/api/products/{pid}/defect-map").json()
    assert m["count"] == st["defects"] > 0 and (m["png_base64"] or m["spread"])
    assert client.get("/api/products/nope/defect-map").status_code == 404


def test_zero_shot_until_enough_photos_then_patchcore(client):
    """< min_good_images (3 here) photos: WinCLIP; reaching it: a full PatchCore build."""
    pid = client.post("/api/products", json={"name": "new"}).json()["id"]
    assert client.post(f"/api/products/{pid}/build").status_code == 202  # no photos at all
    job = _wait_build(client, pid)
    assert job["status"] == "ready" and job["mode"] == "zero_shot" and job["num_images"] == 0
    assert client.get(f"/api/products/{pid}").json()["detector"] == "zero_shot"
    r = _inspect(client, pid, _tex(0))
    assert 0 <= r["score"] <= 1 and r["heatmap_png_base64"]
    frames = [("files", ("f.png", _tex(0), "image/png"))]
    r = client.post(f"/api/inspect/{pid}/frames", files=frames)  # slow mode: a few frames
    assert r.status_code == 200 and len(r.json()["scores"]) == 1
    assert client.post(f"/api/inspect/{pid}/frames", files=frames * 5).status_code == 413

    files = [("files", (f"g{i}.png", _tex(i), "image/png")) for i in range(2)]
    client.post(f"/api/products/{pid}/good-images", files=files)
    client.post(f"/api/products/{pid}/build")
    assert _wait_build(client, pid)["mode"] == "zero_shot"  # 2 < 3: still zero-shot, few-shot
    assert all(
        r["vet_score"] is not None for r in client.get(f"/api/products/{pid}/good-images").json()
    )
    # labels calibrate a zero-shot threshold too: the same photo flips its verdict
    hist = client.get(f"/api/products/{pid}/inspections").json()
    base = client.get(f"/api/products/{pid}").json()["threshold"]
    label = "false_alarm" if hist[0]["is_defect"] else "missed"
    fb = client.put(
        f"/api/products/{pid}/inspections/{hist[0]['id']}/feedback", json={"label": label}
    )
    assert fb.status_code == 200
    product_service.open()  # restart: the zero-shot model reloads from disk
    assert _inspect(client, pid, _tex(0))["is_defect"] is (label == "missed")
    undo = client.put(
        f"/api/products/{pid}/inspections/{hist[0]['id']}/feedback", json={"label": None}
    )
    assert undo.json()["threshold"] == pytest.approx(base)  # undo reverts for zero-shot too

    client.post(
        f"/api/products/{pid}/good-images", files=[("files", ("g2.png", _tex(2), "image/png"))]
    )
    client.post(f"/api/products/{pid}/build")
    job = _wait_build(client, pid)
    assert job["status"] == "ready" and job["mode"] == "full"  # never incremental from zero-shot
    assert client.get(f"/api/products/{pid}").json()["detector"] == "patchcore"


def test_zero_shot_build_explains_a_missing_model(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "zeroshot_dir", tmp_path / "not-installed")
    monkeypatch.setattr(zeroshot, "get_clip", REAL_GET_CLIP)  # undo conftest's fake
    REAL_GET_CLIP.cache_clear()  # with the real model installed, it may be cached already
    pid = client.post("/api/products", json={"name": "new"}).json()["id"]
    client.post(f"/api/products/{pid}/build")
    job = _wait_build(client, pid)
    assert job["status"] == "failed" and "Zero-shot model not installed" in job["error"]
    REAL_GET_CLIP.cache_clear()  # don't leave the failed lookup's state for other tests


def test_defect_map_shows_a_recurring_spot(client):
    pid = _ready_tex_product(client)
    for i in range(4):  # the same defect place every time
        assert _inspect(client, pid, _tex(300 + i, defect=True))["is_defect"]
    m = client.get(f"/api/products/{pid}/defect-map").json()
    assert m["count"] == 4 and m["png_base64"] and m["spread"] is False
    assert m["photo_jpeg_base64"]  # the cover photo, in the same frame as the heatmap


def test_uploads_over_the_size_limit_are_refused(client, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    pid = client.post("/api/products", json={"name": "big"}).json()["id"]
    big = ("files", ("big.png", b"x" * (1024 * 1024 + 1), "image/png"))
    r = client.post(f"/api/products/{pid}/good-images", files=[big])
    assert r.status_code == 413 and "1 MB" in r.json()["detail"]
    ok = ("files", ("ok.png", _png(1), "image/png"))
    assert client.post(f"/api/products/{pid}/good-images", files=[ok]).status_code == 200
