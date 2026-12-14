from datetime import UTC, date, datetime, timedelta

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse

from app.schemas.product import AiStatus, ChatIn, ChatMessageOut, DefectDescription
from app.services import ai_service
from app.services.product_service import product_service
from app.services.vlm import VlmError

router = APIRouter(tags=["ai"])


async def _call(fn, *args):
    """Run a (possibly network-bound) AI call off the event loop; map errors to HTTP."""
    try:
        return await run_in_threadpool(fn, *args)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except ai_service.NotEligible as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except PermissionError as exc:  # chat cap
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, str(exc)) from exc
    except RuntimeError as exc:  # AI switched off / no key
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    except VlmError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc


@router.get("/ai/status")
def ai_status() -> AiStatus:
    """Whether defect description and chat are available (needs VQC_GEMINI_API_KEY)."""
    return ai_service.status()


@router.post("/products/{product_id}/inspections/{inspection_id}/describe")
async def describe_defect(
    product_id: str, inspection_id: int, refresh: bool = False
) -> DefectDescription:
    """Gemini's description of a defect (English), cached after the first call; `refresh=true`
    asks again and replaces it. Sends a good reference photo, the photo and the hottest heatmap
    region to Google. 409 for results that are not defects."""
    return await _call(ai_service.describe, product_id, inspection_id, refresh)


@router.get("/products/{product_id}/inspections/{inspection_id}/chat")
async def chat_history(product_id: str, inspection_id: int) -> list[ChatMessageOut]:
    return await _call(ai_service.history, product_id, inspection_id)


@router.post("/products/{product_id}/inspections/{inspection_id}/chat")
async def ask(product_id: str, inspection_id: int, payload: ChatIn) -> list[ChatMessageOut]:
    """Ask Gemini about this defect; returns the whole chat. 429 after the per-inspection cap."""
    return await _call(ai_service.ask, product_id, inspection_id, payload.question)


@router.get("/products/{product_id}/report", response_class=HTMLResponse)
async def qc_report(
    product_id: str,
    day: date | None = None,
    tz_offset_minutes: int = Query(0, ge=-840, le=840),
) -> HTMLResponse:
    """Printable HTML QC report of one local day (default: today). Uses cached AI
    descriptions only (never calls Gemini)."""
    if product_service.get(product_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found")
    day = day or (datetime.now(UTC) + timedelta(minutes=tz_offset_minutes)).date()
    return HTMLResponse(
        await run_in_threadpool(ai_service.report_html, product_id, day, tz_offset_minutes)
    )
