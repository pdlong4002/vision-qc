import json
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ProductStatus(StrEnum):
    created = "created"  # no / too few good images
    building = "building"  # detector being fitted
    ready = "ready"  # can inspect
    failed = "failed"


class ProductCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str | None = None
    auto_crop: bool = False  # find and crop the product on a plain background first


class Product(BaseModel):
    id: str
    name: str
    description: str | None = None
    status: ProductStatus = ProductStatus.created
    num_good_images: int = 0
    num_new_images: int = 0  # uploaded but not yet in the model (next build adds them)
    auto_crop: bool = False
    cover_image_id: int | None = (
        None  # reference image used as the picture (file: /images/reference/{id})
    )
    threshold: float
    created_at: datetime
    error: str | None = None
    # zero_shot: built with fewer than min_good_images photos (WinCLIP, low confidence)
    detector: Literal["patchcore", "zero_shot"] = "patchcore"


class ProductUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"\S")
    description: str | None = Field(default=None, max_length=500)  # "" clears it
    cover_image_id: int | None = None  # one of this product's reference images
    threshold: float | None = Field(default=None, gt=0)  # manual override; a build recomputes it
    auto_crop: bool | None = None  # changing it discards the model: rebuild needed


class BuildJobOut(BaseModel):
    id: int
    product_id: str
    status: ProductStatus  # building | ready | failed
    mode: str  # full | incremental | zero_shot
    progress: float  # 0..1
    num_images: int
    error: str | None = None
    started_at: datetime
    finished_at: datetime | None = None


class ReferenceImageOut(BaseModel):
    id: int
    filename: str
    in_model: bool
    created_at: datetime
    # score against a bank that never saw this photo (None: not built yet / added from history)
    vet_score: float | None = None
    suspect: bool = False  # scores far above the other photos: check it for a defect
    from_history: bool = False  # added from a confirmed false alarm


class Drift(BaseModel):
    """Recent scores vs. the good photos the model was calibrated on."""

    status: Literal["ok", "drift", "not_enough_data"]
    recent: int  # inspections since the last build that were compared (at most `window`)
    needed: int  # minimum recent inspections before a verdict
    # 25th percentile of recent scores: lighting moves it, defects only lift the top part
    recent_low: float | None
    baseline_mean: float  # held-out good photos at build time
    alert_above: float  # recent_low above this = drift (halfway to a 3-std alarm)


class DayStats(BaseModel):
    day: str  # YYYY-MM-DD in the client's time zone
    total: int
    defects: int
    median_score: float


class ProductStats(BaseModel):
    """Summary of a product's inspection history, for the Insights charts."""

    total: int
    defects: int
    mean_score: float | None
    threshold: float
    bin_edges: list[float]  # score histogram: len(ok_hist) + 1 edges
    ok_hist: list[int]
    defect_hist: list[int]
    false_alarms: int = 0  # inspections the user marked as false alarm
    missed: int = 0  # inspections the user marked as missed defect
    daily: list[DayStats] = []  # last 30 days with inspections, oldest first
    drift: Drift | None = None  # None: no model yet


class DefectMap(BaseModel):
    """Mean heatmap over defects: where on the picture defects usually are."""

    count: int  # defects with a stored heatmap (heatmaps are kept since Phase 3)
    png_base64: str  # grey 64x64, 0 = coolest, 1 = hottest area; empty: count 0 or spread
    spread: bool = False  # defects are all over the product: no area stands out
    # cover photo in the heatmaps' frame (auto-cropped if on, squared); empty if none
    photo_jpeg_base64: str = ""


class DefectDescription(BaseModel):
    """Gemini's reading of a defect (validated: the model's JSON is untrusted)."""

    defect_type: str = Field(max_length=200)
    location: str = Field(max_length=300)
    severity: Literal["low", "medium", "high"]
    description: str = Field(max_length=2000)


DESCRIPTION_SCHEMA = {  # Gemini responseSchema for DefectDescription
    "type": "object",
    "properties": {
        "defect_type": {"type": "string", "description": "defect type, short, English"},
        "location": {"type": "string", "description": "where on the product, English"},
        "severity": {"type": "string", "enum": ["low", "medium", "high"]},
        "description": {"type": "string", "description": "1-3 sentences, English"},
    },
    "required": ["defect_type", "location", "severity", "description"],
}


class AiStatus(BaseModel):
    enabled: bool  # False: no key or switched off (UI hides description and chat)
    model: str | None = None


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class ChatMessageOut(BaseModel):
    role: Literal["user", "model"]
    text: str
    created_at: datetime


class InspectionOut(BaseModel):
    id: int
    product_id: str
    score: float
    threshold: float
    is_defect: bool
    created_at: datetime
    feedback: Literal["false_alarm", "missed"] | None = None
    added_to_references: bool = False
    ai_description: DefectDescription | None = None  # cached; null until asked
    chat_messages: int = 0  # saved chat turns (user + AI) about this inspection

    @field_validator("ai_description", mode="before")
    @classmethod
    def _parse(cls, v):  # stored as JSON text in the DB
        return json.loads(v) if isinstance(v, str) else v


class FeedbackIn(BaseModel):
    # false_alarm: flagged but good; missed: passed but defective; None clears the label
    label: Literal["false_alarm", "missed"] | None


class FeedbackResult(BaseModel):
    inspection: InspectionOut
    threshold: float  # product threshold after re-calibrating on all labels
    note: str | None = None  # e.g. labels that no threshold can satisfy


class FrameScores(BaseModel):
    """Per-frame scores of a video chunk, in upload order (frames are not stored)."""

    scores: list[float]  # 0 where no product was found
    found: list[bool]  # False: auto-crop saw no product in that frame
    threshold: float


class InspectionResult(BaseModel):
    product_id: str
    score: float
    threshold: float
    is_defect: bool
    heatmap_png_base64: str  # empty when not found
    found: bool = True  # False: auto-crop saw no product (score/verdict are meaningless)
    inspection_id: int | None = None  # history row (None: save=false or not found)
    # auto-crop square (x0, y0, x1, y1) as fractions of the photo; may exceed 0..1 at the edges.
    # The heatmap covers this box (or the whole photo when None).
    crop_box: list[float] | None = None
