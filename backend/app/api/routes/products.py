from fastapi import APIRouter, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.api.uploads import read_upload
from app.schemas.product import (
    BuildJobOut,
    DefectMap,
    FeedbackIn,
    FeedbackResult,
    InspectionOut,
    Product,
    ProductCreate,
    ProductStats,
    ProductStatus,
    ProductUpdate,
    ReferenceImageOut,
)
from app.services.product_service import product_service

router = APIRouter(prefix="/products", tags=["products"])


def _get_or_404(product_id: str) -> Product:
    product = product_service.get(product_id)
    if product is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found")
    return product


@router.post("", status_code=status.HTTP_201_CREATED)
def create_product(payload: ProductCreate) -> Product:
    return product_service.create(payload)


@router.get("")
def list_products() -> list[Product]:
    return product_service.list()


@router.get("/{product_id}")
def get_product(product_id: str) -> Product:
    return _get_or_404(product_id)


@router.patch("/{product_id}")
def update_product(product_id: str, payload: ProductUpdate) -> Product:
    """Rename, pick the cover photo, override the threshold (a build recomputes it) and/or
    turn auto-crop on/off (discards the model: build again)."""
    product = _get_or_404(product_id)
    if payload.auto_crop is not None and product.status == ProductStatus.building:
        raise HTTPException(status.HTTP_409_CONFLICT, "Wait for the build to finish")
    try:
        return product_service.update(
            product_id,
            payload.threshold,
            payload.auto_crop,
            name=payload.name,
            cover_image_id=payload.cover_image_id,
            description=payload.description,
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc


@router.get("/{product_id}/good-images")
def list_good_images(product_id: str) -> list[ReferenceImageOut]:
    """Reference images, newest first. File: GET /images/reference/{id}."""
    _get_or_404(product_id)
    return product_service.list_reference_images(product_id)


@router.delete("/{product_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_product(product_id: str) -> None:
    """Delete the product with its photos, inspection history and model. Cannot be undone."""
    product = _get_or_404(product_id)
    if product.status == ProductStatus.building:
        raise HTTPException(status.HTTP_409_CONFLICT, "Wait for the build to finish")
    product_service.delete(product_id)


@router.delete("/{product_id}/good-images/{image_id}")
def delete_good_image(product_id: str, image_id: int) -> Product:
    """Remove one reference photo (e.g. flagged `suspect`). If the model used it, the model is
    dropped and the product needs a full build before inspecting again."""
    product = _get_or_404(product_id)
    if product.status == ProductStatus.building:
        raise HTTPException(status.HTTP_409_CONFLICT, "Wait for the build to finish")
    try:
        return product_service.delete_reference_image(product_id, image_id)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc


@router.get("/{product_id}/stats")
async def product_stats(
    product_id: str, tz_offset_minutes: int = Query(0, ge=-840, le=840)
) -> ProductStats:
    """Totals, score histogram, per-day counts and drift (for the Insights tab).
    `tz_offset_minutes`: the viewer's offset east of UTC (days split at local midnight)."""
    _get_or_404(product_id)
    # may load the model from disk for the drift baseline
    return await run_in_threadpool(product_service.stats, product_id, tz_offset_minutes)


@router.get("/{product_id}/defect-map")
async def defect_map(product_id: str) -> DefectMap:
    """Where defects usually are: mean heatmap of defective inspections (product-relative
    when auto-crop is on). Only inspections made since Phase 3 have a stored heatmap."""
    _get_or_404(product_id)
    return await run_in_threadpool(product_service.defect_map, product_id)


@router.get("/{product_id}/inspections/{inspection_id}")
def get_inspection(product_id: str, inspection_id: int) -> InspectionOut:
    """One inspection (with its cached AI description, if any)."""
    _get_or_404(product_id)
    insp = product_service.get_inspection(product_id, inspection_id)
    if insp is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Inspection not found")
    return insp


@router.put("/{product_id}/inspections/{inspection_id}/feedback")
async def set_feedback(product_id: str, inspection_id: int, payload: FeedbackIn) -> FeedbackResult:
    """Mark a result as a false alarm or a missed defect (null clears it). The threshold is
    re-calibrated on all labels, so later inspections change."""
    _get_or_404(product_id)
    try:
        # re-scores labelled photos with the current model
        return await run_in_threadpool(
            product_service.set_feedback, product_id, inspection_id, payload.label
        )
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc


@router.post(
    "/{product_id}/inspections/{inspection_id}/to-reference",
    status_code=status.HTTP_201_CREATED,
)
def add_inspection_to_references(product_id: str, inspection_id: int) -> Product:
    """Copy a false-alarm photo into the reference photos; the next build (quick, incremental)
    adds it to the model."""
    product = _get_or_404(product_id)
    if product.status == ProductStatus.building:
        raise HTTPException(status.HTTP_409_CONFLICT, "Wait for the build to finish")
    try:
        return product_service.add_inspection_to_references(product_id, inspection_id)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc


@router.get("/{product_id}/inspections")
def list_inspections(
    product_id: str,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> list[InspectionOut]:
    """Inspection history, newest first. File: GET /images/inspection/{id}."""
    _get_or_404(product_id)
    return product_service.list_inspections(product_id, limit, offset)


@router.post("/{product_id}/good-images")
async def upload_good_images(product_id: str, files: list[UploadFile]) -> Product:
    """Upload defect-free reference images for this product."""
    _get_or_404(product_id)
    payload = [(f.filename or "image.png", await read_upload(f)) for f in files]
    try:
        return product_service.add_good_images(product_id, payload)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Invalid image: {exc}") from exc


@router.post("/{product_id}/build", status_code=status.HTTP_202_ACCEPTED)
def build_detector(product_id: str, full: bool = False) -> Product:
    """Start fitting the detector (async). With fewer than `min_good_images` photos (even 0)
    the product gets a zero-shot model (WinCLIP, low confidence); otherwise PatchCore, where a
    ready product with new images only adds those to its memory bank, unless `full=true`.
    Poll GET /build for progress."""
    product = _get_or_404(product_id)
    if product.status == ProductStatus.building:
        raise HTTPException(status.HTTP_409_CONFLICT, "Build already running")
    product_service.submit_build(product_service.start_build(product_id, full))
    return product_service.get(product_id)


@router.get("/{product_id}/build")
def get_build(product_id: str) -> BuildJobOut:
    """Latest build job of this product, with progress in [0, 1]."""
    _get_or_404(product_id)
    job = product_service.latest_job(product_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No build yet")
    return job
