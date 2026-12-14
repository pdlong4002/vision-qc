from fastapi import APIRouter, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from PIL import UnidentifiedImageError

from app.api.uploads import read_upload
from app.schemas.product import FrameScores, InspectionResult, Product, ProductStatus
from app.services.product_service import png_base64, product_service

router = APIRouter(prefix="/inspect", tags=["inspect"])

MAX_FRAMES_PER_REQUEST = 32  # video is sent in small chunks; caps memory per request
ZERO_SHOT_MAX_FRAMES = 4  # ~3-10 s each: keeps one request under a minute


def _ready_product(product_id: str) -> Product:
    product = product_service.get(product_id)
    if product is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found")
    if product.status != ProductStatus.ready:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Product not ready ({product.status})")
    return product


@router.post("/{product_id}")
async def inspect_image(product_id: str, file: UploadFile, save: bool = True) -> InspectionResult:
    """Score one photo. `save=false` previews (e.g. a video frame) without adding history."""
    product = _ready_product(product_id)
    try:
        # CPU-heavy (~0.3 s): off the event loop so live-camera requests don't block others
        result, box, inspection_id = await run_in_threadpool(
            product_service.inspect,
            product_id,
            await read_upload(file),
            file.filename or "image.png",
            save=save,
        )
    except UnidentifiedImageError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Not a readable image") from exc
    if result is None:  # auto-crop: no product in the picture
        return InspectionResult(
            product_id=product_id,
            score=0.0,
            threshold=product.threshold,
            is_defect=False,
            heatmap_png_base64="",
            found=False,
        )
    return InspectionResult(
        product_id=product_id,
        score=result.score,
        threshold=product.threshold,
        is_defect=result.is_defect,
        heatmap_png_base64=png_base64(result.heatmap),
        inspection_id=inspection_id,
        crop_box=list(box) if box else None,
    )


@router.post("/{product_id}/frames")
async def score_frames(product_id: str, files: list[UploadFile]) -> FrameScores:
    """Score a chunk of video frames (live camera or uploaded video, sampled in the browser).
    Nothing is stored: the client saves the worst frame with POST /inspect/{id} at the end."""
    # zero-shot takes seconds per frame on a CPU: small requests (the browser samples sparsely)
    limit = ZERO_SHOT_MAX_FRAMES if _ready_product(product_id).detector == "zero_shot" else None
    if limit and len(files) > limit:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"Zero-shot model: at most {limit} frames per request",
        )
    if len(files) > MAX_FRAMES_PER_REQUEST:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"At most {MAX_FRAMES_PER_REQUEST} frames per request",
        )
    try:
        scores, found, threshold = await run_in_threadpool(
            product_service.score_frames, product_id, [await read_upload(f) for f in files]
        )
    except UnidentifiedImageError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "A frame is not a readable image") from exc
    return FrameScores(scores=scores, found=found, threshold=threshold)
