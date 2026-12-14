"""Vision-language model client (Gemini REST, stdlib only).

Behind `VlmClient` so another provider can replace it. The key goes in the `x-goog-api-key`
header only (never in the URL: urllib errors and logs would show it). Model output is untrusted:
callers validate JSON with Pydantic and render text as plain text.
"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
from typing import Protocol

import numpy as np
from PIL import Image

from app.core.config import settings

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
TIMEOUT_S = 60
RETRY_WAITS_S = (2, 5)  # seconds before retrying a 429 / 503 (Gemini overloaded)

Content = dict  # {"role": "user" | "model", "parts": [...]}, as the Gemini API uses


class VlmError(Exception):
    """The model call failed or gave no usable answer (shown to the user, HTTP 502)."""


class VlmClient(Protocol):
    model: str

    def generate(self, contents: list[Content], system: str, schema: dict | None = None) -> Content:
        """The model's reply turn (its parts kept as returned, for multi-turn chat)."""
        ...


def image_part(image: np.ndarray, max_side: int = 1024) -> dict:
    """RGB array -> inline JPEG part, longest side <= max_side (phone photos are several MB)."""
    img = Image.fromarray(image).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return {
        "inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}
    }


def build_request(contents: list[Content], system: str, schema: dict | None) -> dict:
    if not contents or contents[-1]["role"] != "user":
        raise ValueError("A request must end with a user turn")
    body: dict = {"contents": contents, "systemInstruction": {"parts": [{"text": system}]}}
    if schema is not None:  # no sampling parameters: newer models reject them
        body["generationConfig"] = {
            "responseMimeType": "application/json",
            "responseSchema": schema,
        }
    return body


def parse_response(body: dict) -> Content:
    blocked = (body.get("promptFeedback") or {}).get("blockReason")
    if blocked:
        raise VlmError(f"Gemini blocked the request ({blocked})")
    candidates = body.get("candidates") or []
    if not candidates:
        raise VlmError("Gemini returned no answer")
    cand = candidates[0]
    content = cand.get("content") or {}
    if not any(p.get("text") for p in content.get("parts") or []):
        raise VlmError(f"Gemini returned no text (finish reason: {cand.get('finishReason', '?')})")
    return {"role": "model", "parts": content["parts"]}


def text_of(content: Content) -> str:
    # thought parts (if any) are kept in history but are not the answer
    return "".join(p.get("text", "") for p in content.get("parts", []) if not p.get("thought"))


def _http_message(code: int, body: bytes) -> str:
    """One readable sentence for the UI instead of Google's raw JSON."""
    if code in (429, 503):
        return "Gemini is busy right now (too many requests). Try again in a minute."
    try:
        detail = json.loads(body)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        detail = body.decode(errors="replace")[:300]
    hint = " Check VQC_GEMINI_MODEL." if code in (400, 404) else ""
    hint = " Check VQC_GEMINI_API_KEY." if code in (401, 403) else hint
    return f"Gemini error {code}: {detail}{hint}"


class GeminiClient:
    def __init__(self, api_key: str, model: str) -> None:
        self._key, self.model = api_key, model

    def generate(self, contents: list[Content], system: str, schema: dict | None = None) -> Content:
        req = urllib.request.Request(
            API.format(model=self.model),
            data=json.dumps(build_request(contents, system, schema)).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": self._key},
        )
        for wait in (*RETRY_WAITS_S, None):
            try:
                with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                    return parse_response(json.loads(resp.read()))
            except urllib.error.HTTPError as exc:  # Gemini's own message, e.g. unknown model
                if exc.code in (429, 503) and wait is not None:  # overloaded: usually brief
                    time.sleep(wait)
                    continue
                raise VlmError(_http_message(exc.code, exc.read())) from None
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                raise VlmError(f"Gemini unreachable: {exc.__class__.__name__}") from None


def get_vlm() -> VlmClient | None:
    """None when AI is switched off or no key is set: the app hides these features."""
    if not settings.ai_enabled or not settings.gemini_api_key:
        return None
    return GeminiClient(settings.gemini_api_key, settings.gemini_model)
