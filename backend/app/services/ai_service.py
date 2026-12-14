# ruff: noqa: E501 - prompt texts and the HTML report template read better unwrapped
"""Gemini defect description, chat about one inspection, and the daily QC report.

Gemini is only called on demand, for defects, and descriptions are cached in the DB; the report
uses cached descriptions only. DB sessions are never held open across a network call.
"""

from __future__ import annotations

import base64
import html
import io
import json
from datetime import UTC, date, datetime, time, timedelta

import numpy as np
from PIL import Image
from pydantic import ValidationError
from sqlmodel import select

from app.core.config import settings
from app.db import ChatMessage, Inspection, ProductRow, ReferenceImage
from app.ml.autocrop import find_product
from app.schemas.product import (
    DESCRIPTION_SCHEMA,
    AiStatus,
    ChatMessageOut,
    DefectDescription,
)
from app.services import vlm
from app.services.product_service import _heat_path, load_image, product_service

SYSTEM = (
    "You are a quality control (QC) engineer in a factory. An anomaly detection system flagged a "
    "product as possibly defective. You get, each labelled: a GOOD reference photo of the same "
    "product (when available), the INSPECTED photo, and the area of the inspected photo the system "
    "found most unusual. First compare the inspected photo with the good one: what is missing, "
    "extra, broken, bent, discoloured or out of place. Base the conclusion on that difference, not "
    "on guesses; if they look the same, say the product may be fine. Be brief. Plain text only, no "
    "markdown (no **, #, bullet lists). Answer in English, unless the user's latest question is in "
    "another language: then answer in that language."
)
HOT = 0.8  # heatmap cells >= HOT x max form the crop
REPORT_MAX_DEFECTS = 50  # thumbnails in one report (keeps the HTML small)


class NotEligible(Exception):
    """Gemini is only asked about defects (HTTP 409)."""


def status() -> AiStatus:
    client = vlm.get_vlm()
    return AiStatus(enabled=client is not None, model=client.model if client else None)


def _client() -> vlm.VlmClient:
    client = vlm.get_vlm()
    if client is None:
        raise RuntimeError("AI is off: set VQC_GEMINI_API_KEY in backend/.env")
    return client


def _load(product_id: str, inspection_id: int) -> tuple[Inspection, ProductRow]:
    with product_service._session() as s:
        insp = s.get(Inspection, inspection_id)
        if insp is None or insp.product_id != product_id:
            raise LookupError("Inspection not found")
        defect = (insp.is_defect and insp.feedback != "false_alarm") or insp.feedback == "missed"
        if not defect:
            raise NotEligible("Only defects are sent to the AI")
        return insp, s.get(ProductRow, product_id)


def hot_crop(image: np.ndarray, heat: np.ndarray, auto_crop: bool) -> np.ndarray | None:
    """The hottest heatmap region of the photo (padded), or None. The heatmap covers the
    detector input: the auto-crop square (found again on the photo) or the whole photo."""
    hot = np.argwhere(heat >= HOT * heat.max()) if heat.max() > 0 else np.zeros((0, 2))
    if not len(hot):
        return None
    n = heat.shape[0]
    (y0, x0), (y1, x1) = hot.min(0) / n, (hot.max(0) + 1) / n
    box = find_product(image) if auto_crop else (0.0, 0.0, 1.0, 1.0)
    if box is None:
        return None
    bx0, by0, bx1, by1 = box
    pad = 0.25 * max(x1 - x0, y1 - y0)
    h, w = image.shape[:2]
    left = int(np.clip(bx0 + (x0 - pad) * (bx1 - bx0), 0, 1) * w)
    right = int(np.clip(bx0 + (x1 + pad) * (bx1 - bx0), 0, 1) * w)
    top = int(np.clip(by0 + (y0 - pad) * (by1 - by0), 0, 1) * h)
    bottom = int(np.clip(by0 + (y1 + pad) * (by1 - by0), 0, 1) * h)
    return image[top:bottom, left:right] if right > left and bottom > top else None


def _good_photo(product: ProductRow) -> np.ndarray | None:
    """The product's cover photo, else its first reference photo (None: zero-shot with none)."""
    with product_service._session() as s:
        ref = s.get(ReferenceImage, product.cover_image_id) if product.cover_image_id else None
        ref = (
            ref
            or s.exec(
                select(ReferenceImage)
                .where(ReferenceImage.product_id == product.id)
                .order_by(ReferenceImage.id)
            ).first()
        )
        path = ref.path if ref else None
    try:
        return load_image((settings.data_dir / path).read_bytes()) if path else None
    except OSError:  # file gone: describe without the comparison
        return None


def _context(insp: Inspection, product: ProductRow) -> list[dict]:
    """Parts every request starts with: a good reference photo (so the model can compare instead
    of guessing what the product should look like), the photo, the hot crop, product and scores."""
    auto_crop = product.auto_crop
    parts = []
    good = _good_photo(product)
    if good is not None:
        parts += [{"text": "GOOD reference photo:"}, vlm.image_part(good)]
    image = load_image((settings.data_dir / insp.path).read_bytes())
    parts += [{"text": "INSPECTED photo:"}, vlm.image_part(image)]
    heat_file = _heat_path(insp.path)
    if heat_file.is_file():  # inspections from before Phase 3 have no heatmap
        with Image.open(heat_file) as im:
            crop = hot_crop(image, np.asarray(im, dtype=np.float32) / 255, auto_crop)
        if crop is not None:
            parts += [
                {"text": "Most unusual area of the inspected photo:"},
                vlm.image_part(crop, 512),
            ]
    about = f"Product: {product.name}" + (
        f" ({product.description})" if product.description else ""
    )
    parts.append(
        {
            "text": f"{about}. Anomaly score {insp.score:.2f} (threshold {insp.threshold:.2f}; higher = more unusual)."
        }
    )
    return parts


def describe(product_id: str, inspection_id: int, refresh: bool = False) -> DefectDescription:
    """Cached description; `refresh` asks Gemini again and replaces it (e.g. one made before
    the good-photo comparison, or after changing the cover photo or the model)."""
    insp, product = _load(product_id, inspection_id)
    if insp.ai_description and not refresh:
        return DefectDescription.model_validate_json(insp.ai_description)
    client = _client()
    prompt = (
        "Describe the defect in English: defect type, location on the product, severity "
        "(low/medium/high) and a 1-3 sentence description."
    )
    reply = client.generate(
        [{"role": "user", "parts": [*_context(insp, product), {"text": prompt}]}],
        SYSTEM,
        DESCRIPTION_SCHEMA,
    )
    try:
        desc = DefectDescription.model_validate_json(vlm.text_of(reply))
    except ValidationError as exc:
        raise vlm.VlmError(
            f"Gemini's answer did not match the expected format ({exc.error_count()} errors)"
        ) from None
    with product_service._session() as s:
        row = s.get(Inspection, inspection_id)
        row.ai_description = desc.model_dump_json()
        s.add(row)
        s.commit()
    return desc


def _messages(inspection_id: int) -> list[ChatMessage]:
    with product_service._session() as s:
        return list(
            s.exec(
                select(ChatMessage)
                .where(ChatMessage.inspection_id == inspection_id)
                .order_by(ChatMessage.id)
            )
        )


def history(product_id: str, inspection_id: int) -> list[ChatMessageOut]:
    _load(product_id, inspection_id)
    return [
        ChatMessageOut(role=m.role, text=m.text, created_at=m.created_at)
        for m in _messages(inspection_id)
    ]


def ask(product_id: str, inspection_id: int, question: str) -> list[ChatMessageOut]:
    """Ask one question; returns the whole chat. PermissionError when the cap is reached."""
    insp, product = _load(product_id, inspection_id)
    client = _client()
    past = _messages(inspection_id)
    if sum(m.role == "user" for m in past) >= settings.ai_chat_max_messages:
        raise PermissionError(f"Chat limit reached ({settings.ai_chat_max_messages} questions)")
    first = [*_context(insp, product)]
    if insp.ai_description:
        first.append({"text": f"Existing description: {insp.ai_description}"})
    contents = [{"role": m.role, "parts": json.loads(m.parts)} for m in past]
    question_parts = [{"text": question}]
    if contents:  # the photo travels with the first user turn
        contents[0] = {"role": "user", "parts": first + contents[0]["parts"]}
        contents.append({"role": "user", "parts": question_parts})
    else:
        contents = [{"role": "user", "parts": first + question_parts}]
    reply = client.generate(contents, SYSTEM)
    with product_service._session() as s:
        for role, parts, text in (
            ("user", question_parts, question),
            ("model", reply["parts"], vlm.text_of(reply)),
        ):
            s.add(
                ChatMessage(
                    inspection_id=inspection_id, role=role, text=text, parts=json.dumps(parts)
                )
            )
        s.commit()
    return history(product_id, inspection_id)


def _thumb(path) -> str:
    try:
        img = Image.open(settings.data_dir / path).convert("RGB")
    except OSError:
        return ""
    img.thumbnail((160, 160))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def report_html(product_id: str, day: date, tz_offset_minutes: int = 0) -> str:
    """Self-contained HTML QC report of one local day (print it to PDF from the browser).
    Every text is escaped: names, descriptions and model output are untrusted."""
    shift = timedelta(minutes=tz_offset_minutes)
    start = datetime.combine(day, time(), UTC) - shift  # local midnight, in UTC
    with product_service._session() as s:
        product = s.get(ProductRow, product_id)
        rows = list(
            s.exec(
                select(Inspection)
                .where(
                    Inspection.product_id == product_id,
                    Inspection.created_at >= start,
                    Inspection.created_at < start + timedelta(days=1),
                )
                .order_by(Inspection.id)
            )
        )
    e = html.escape
    defects = [
        r for r in rows if (r.is_defect and r.feedback != "false_alarm") or r.feedback == "missed"
    ]
    items = []
    for r in defects[:REPORT_MAX_DEFECTS]:
        desc = DefectDescription.model_validate_json(r.ai_description) if r.ai_description else None
        local = (r.created_at.replace(tzinfo=None) + shift).strftime("%H:%M")
        mark = '<span class="tag warn">missed (marked)</span>' if r.feedback == "missed" else ""
        if desc:
            ai = (
                f'<p class="type">{e(desc.defect_type)} <span class="tag sev-{e(desc.severity)}">'
                f"{e(desc.severity)}</span></p>"
                f'<p class="where">{e(desc.location)}</p><p>{e(desc.description)}</p>'
            )
        else:
            ai = '<p class="muted">No AI description yet (ask for one in the app).</p>'
        thumb = _thumb(r.path)
        img = (
            f'<img src="{thumb}" alt="Inspection {r.id}">' if thumb else '<div class="noimg"></div>'
        )
        over = (r.score / r.threshold - 1) * 100 if r.threshold else 0
        items.append(
            f'<article class="card">{img}<div class="body">'
            f'<div class="meta"><b>#{r.id}</b><span>{local}</span>{mark}</div>'
            f'<div class="score"><b>{r.score:.2f}</b> / {r.threshold:.2f}'
            f'<span class="muted"> ({over:+.0f}% vs threshold)</span></div>{ai}</div></article>'
        )
    more = len(defects) - len(items)
    rate = f"{len(defects) / len(rows):.1%}" if rows else "—"
    generated = datetime.now(UTC) + shift
    desc_line = f'<p class="sub">{e(product.description)}</p>' if product.description else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QC report · {e(product.name)} · {day}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@400;600;800&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{{--ink:#1F3442;--paper:#FBF7EE;--merino:#F5EEDD;--rock:#84B3CE;--venice:#16587B;--defect:#C4553A;--muted:#5B6B75}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--merino);color:var(--ink);font:15px/1.45 "Bricolage Grotesque",system-ui,sans-serif}}
.wrap{{max-width:1100px;margin:0 auto;padding:24px 16px 48px}}
.mono,.score b,.kpi b{{font-family:"DM Mono",ui-monospace,monospace}}
header{{background:var(--rock);border:3px solid var(--ink);border-radius:22px;box-shadow:6px 6px 0 var(--ink);
  padding:20px 24px;display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px;align-items:flex-end}}
.brand{{font-weight:800;font-size:15px;letter-spacing:-.02em}}.brand span{{color:var(--defect)}}
h1{{margin:4px 0 0;font-size:40px;line-height:1.05;font-weight:800;letter-spacing:-.04em}}
.sub{{margin:4px 0 0;color:var(--ink);opacity:.75}}
.when{{text-align:right;font-size:14px}}.when b{{display:block;font-size:22px;font-family:"DM Mono",monospace}}
button{{font:inherit;font-weight:700;background:var(--paper);color:var(--ink);border:2.5px solid var(--ink);border-radius:14px;
  padding:8px 16px;box-shadow:3px 3px 0 var(--ink);cursor:pointer;margin-top:8px}}
button:active{{transform:translate(2px,2px);box-shadow:none}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:16px;margin:24px 0}}
.kpi{{background:var(--paper);border:3px solid var(--ink);border-radius:18px;box-shadow:4px 4px 0 var(--ink);padding:14px 18px}}
.kpi span{{color:var(--muted);font-size:13px}}.kpi b{{display:block;font-size:32px;font-weight:500}}
.kpi.bad b{{color:var(--defect)}}
h2{{font-size:24px;font-weight:800;letter-spacing:-.03em;margin:8px 0 12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:16px}}
.card{{display:flex;gap:16px;background:var(--paper);border:3px solid var(--ink);border-radius:18px;
  box-shadow:4px 4px 0 var(--ink);padding:14px;break-inside:avoid}}
.card img,.noimg{{width:150px;height:150px;object-fit:cover;border-radius:12px;border:2px solid var(--ink);flex:none;background:var(--ink)}}
.body{{min-width:0;display:flex;flex-direction:column;gap:6px}}.body p{{margin:0}}
.meta{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:13px;color:var(--muted)}}.meta b{{color:var(--ink);font-family:"DM Mono",monospace}}
.score{{font-size:14px}}.score b{{font-size:22px;color:var(--defect)}}
.type{{font-weight:800;font-size:17px}}.where{{color:var(--muted);font-size:13px}}
.tag{{display:inline-block;border:2px solid var(--ink);border-radius:999px;padding:0 8px;font-size:12px;font-weight:700;vertical-align:2px}}
.sev-high{{background:var(--defect);color:var(--paper)}}.sev-medium{{background:#E3A857}}.sev-low{{background:var(--rock)}}
.warn{{background:#F2E2C4}}.muted{{color:var(--muted)}}
.empty{{background:var(--paper);border:3px dashed var(--ink);border-radius:18px;padding:24px;text-align:center;color:var(--muted)}}
footer{{margin-top:24px;font-size:12px;color:var(--muted)}}
@media (max-width:560px){{.card{{flex-direction:column}}.card img,.noimg{{width:100%;height:200px}}h1{{font-size:30px}}}}
/* the PDF keeps the page's colours (browsers drop backgrounds when printing unless told not to) */
html{{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
@page{{size:A4;margin:0}}
@media print{{button{{display:none}}.wrap{{padding:10mm 12mm}}
  .grid{{grid-template-columns:1fr 1fr;gap:10px}}.card{{gap:10px;padding:10px}}
  .card img,.noimg{{width:96px;height:96px}}.kpis{{margin:16px 0;grid-template-columns:repeat(4,1fr)}}h1{{font-size:32px}}
  .card,.kpi{{break-inside:avoid;page-break-inside:avoid}}}}
</style></head><body><div class="wrap">
<header><div><div class="brand">vision<span>qc</span> · QC report</div><h1>{e(product.name)}</h1>{desc_line}</div>
<div class="when"><b>{day}</b>generated {generated:%Y-%m-%d %H:%M}<br><button onclick="print()">Print / Save as PDF</button></div></header>
<section class="kpis" aria-label="Summary">
<div class="kpi"><span>Inspections</span><b>{len(rows)}</b></div>
<div class="kpi bad"><span>Defects</span><b>{len(defects)}</b></div>
<div class="kpi"><span>Defect rate</span><b>{rate}</b></div>
<div class="kpi"><span>Current threshold</span><b>{product.threshold:.2f}</b></div>
</section>
<h2>Defects</h2>
{'<div class="grid">' + "".join(items) + "</div>" if items else '<p class="empty">No defects this day.</p>'}
{f'<p class="muted">… and {more} more defects (first {REPORT_MAX_DEFECTS} shown).</p>' if more > 0 else ""}
<footer>Scores: higher = more unusual; a photo is a defect at or above the threshold. AI descriptions come from Google Gemini and can be wrong.</footer>
</div></body></html>"""
