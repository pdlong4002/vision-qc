from fastapi import HTTPException, UploadFile, status

from app.core.config import settings


async def read_upload(file: UploadFile) -> bytes:
    """The uploaded bytes, or 413 when larger than VQC_MAX_UPLOAD_MB (reads at most limit + 1)."""
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"{file.filename or 'File'} is larger than {settings.max_upload_mb} MB",
        )
    return data
