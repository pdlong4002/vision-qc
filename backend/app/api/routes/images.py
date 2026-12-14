from typing import Literal

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from app.services.product_service import product_service

router = APIRouter(prefix="/images", tags=["images"])


@router.get("/{kind}/{image_id}")
def get_image(kind: Literal["reference", "inspection"], image_id: int) -> FileResponse:
    """Stored image file (path comes from the DB, never from the client)."""
    path = product_service.image_path(kind, image_id)
    if path is None or not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image not found")
    # ids restart when the DB is recreated: always revalidate (ETag) instead of trusting the cache
    return FileResponse(path, headers={"Cache-Control": "no-cache"})
