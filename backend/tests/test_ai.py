import json

import numpy as np
import pytest

from app.core.config import settings
from app.services import ai_service, vlm
from tests.test_api import _inspect, _ready_tex_product, _tex, client  # noqa: F401 - fixture

DESC = {
    "defect_type": "nứt <b>vỡ</b>",
    "location": "góc trên",
    "severity": "high",
    "description": "<script>alert(1)</script> vết nứt",
}


class FakeVlm:
    model = "fake-model"

    def __init__(self, answer: str = json.dumps(DESC)) -> None:
        self.calls: list[list[dict]] = []
        self.answer = answer

    def generate(self, contents, system, schema=None):
        assert contents[-1]["role"] == "user" and system
        self.calls.append(contents)
        text = self.answer if schema else f"trả lời {len(self.calls)}"
        return {"role": "model", "parts": [{"text": text, "thoughtSignature": "sig"}]}


@pytest.fixture
def fake(monkeypatch):
    f = FakeVlm()
    monkeypatch.setattr(vlm, "get_vlm", lambda: f)
    return f


def _defect_and_ok(client):  # noqa: F811
    pid = _ready_tex_product(client)
    bad = _inspect(client, pid, _tex(50, defect=True))
    ok = _inspect(client, pid, _tex(0))
    assert bad["is_defect"] and not ok["is_defect"] and bad["inspection_id"]
    return pid, bad["inspection_id"], ok["inspection_id"]


def test_request_and_response_handling():
    body = vlm.build_request(
        [{"role": "user", "parts": [{"text": "q"}]}], "sys", {"type": "object"}
    )
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "temperature" not in json.dumps(body)  # newer models reject sampling parameters
    with pytest.raises(ValueError):  # must end on a user turn
        vlm.build_request([{"role": "model", "parts": [{"text": "a"}]}], "sys", None)

    ok = {"candidates": [{"content": {"parts": [{"text": "x", "thought": True}, {"text": "hi"}]}}]}
    assert vlm.text_of(vlm.parse_response(ok)) == "hi"
    for bad, why in (
        ({"promptFeedback": {"blockReason": "SAFETY"}}, "blocked"),
        ({"candidates": []}, "no answer"),
        ({"candidates": [{"finishReason": "SAFETY", "content": {}}]}, "SAFETY"),
    ):
        with pytest.raises(vlm.VlmError, match=why):
            vlm.parse_response(bad)


def test_hot_crop_maps_heatmap_to_photo():
    image = np.zeros((200, 400, 3), np.uint8)
    heat = np.zeros((64, 64), np.float32)
    heat[:8, -8:] = 1  # top-right corner of the detector input
    crop = ai_service.hot_crop(image, heat, auto_crop=False)
    assert crop is not None and crop.shape[0] < 60 and crop.shape[1] < 120
    assert ai_service.hot_crop(image, np.zeros((64, 64)), auto_crop=False) is None


def test_ai_off_without_key(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "gemini_api_key", None)
    assert client.get("/api/ai/status").json() == {"enabled": False, "model": None}
    pid, bad, _ = _defect_and_ok(client)
    r = client.post(f"/api/products/{pid}/inspections/{bad}/describe")
    assert r.status_code == 503 and "VQC_GEMINI_API_KEY" in r.json()["detail"]


def test_describe_is_cached_and_only_for_defects(client, fake, monkeypatch):  # noqa: F811
    assert client.get("/api/ai/status").json()["enabled"] is True
    pid, bad, ok = _defect_and_ok(client)
    url = f"/api/products/{pid}/inspections/{bad}/describe"
    first = client.post(url).json()
    assert first["severity"] == "high" and len(fake.calls) == 1
    parts = fake.calls[0][0]["parts"]
    assert sum("inlineData" in p for p in parts) == 3  # good reference + photo + hottest region
    assert client.post(url).json() == first and len(fake.calls) == 1  # cached: no new call
    assert (
        client.post(url + "?refresh=true").json() == first and len(fake.calls) == 2
    )  # asked again
    assert client.get(f"/api/products/{pid}/inspections/{bad}").json()["ai_description"] == first
    assert client.post(f"/api/products/{pid}/inspections/{ok}/describe").status_code == 409
    assert client.post(f"/api/products/{pid}/inspections/9999/describe").status_code == 404

    fake.answer = '{"defect_type": "x"}'  # model ignored the schema
    pid2, bad2, _ = _defect_and_ok(client)
    r = client.post(f"/api/products/{pid2}/inspections/{bad2}/describe")
    assert r.status_code == 502 and "format" in r.json()["detail"]


def test_chat_keeps_history_and_has_a_cap(client, fake, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "ai_chat_max_messages", 2)
    pid, bad, _ = _defect_and_ok(client)
    url = f"/api/products/{pid}/inspections/{bad}/chat"
    assert client.get(url).json() == []
    client.post(url, json={"question": "Lỗi gì?"})
    chat = client.post(url, json={"question": "Nặng không?"}).json()
    assert [m["role"] for m in chat] == ["user", "model", "user", "model"]
    assert chat[3]["text"] == "trả lời 2"
    second = fake.calls[1]  # photo once, model turn sent back unchanged, ends on the question
    assert [c["role"] for c in second] == ["user", "model", "user"]
    assert (
        any("inlineData" in p for p in second[0]["parts"])
        and second[1]["parts"][0]["thoughtSignature"]
    )
    assert client.post(url, json={"question": "?"}).status_code == 429
    # History shows how much was said, and the chat can be reopened from there
    row = next(h for h in client.get(f"/api/products/{pid}/inspections").json() if h["id"] == bad)
    assert row["chat_messages"] == 4
    assert client.get(f"/api/products/{pid}/inspections/{bad}").json()["chat_messages"] == 4
    assert client.post(url, json={"question": ""}).status_code == 422

    assert client.delete(f"/api/products/{pid}").status_code == 204  # chats go with it


def test_report_escapes_untrusted_text(client, fake):  # noqa: F811
    pid, bad, _ = _defect_and_ok(client)
    client.patch(f"/api/products/{pid}", json={"name": "<script>x</script>"})
    client.post(f"/api/products/{pid}/inspections/{bad}/describe")
    r = client.get(f"/api/products/{pid}/report")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    page = r.text
    assert "<script>x" not in page and "&lt;script&gt;x" in page
    assert "<script>alert" not in page and "nứt &lt;b&gt;vỡ" in page
    assert "data:image/jpeg;base64," in page
    assert "No defects this day" in client.get(f"/api/products/{pid}/report?day=2020-01-01").text


def test_gemini_http_errors_read_as_one_sentence():
    busy = vlm._http_message(503, b'{"error": {"code": 503, "message": "high demand"}}')
    assert busy.startswith("Gemini is busy") and "{" not in busy
    bad = vlm._http_message(404, b'{"error": {"message": "model not found"}}')
    assert bad == "Gemini error 404: model not found Check VQC_GEMINI_MODEL."
    assert "VQC_GEMINI_API_KEY" in vlm._http_message(403, b"not json")
