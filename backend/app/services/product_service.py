"""Product registry + detector building, persisted in SQLite (app/db.py).

Images and memory banks are files on disk; the DB stores their relative paths. Fitted detectors
are cached in memory and lazily reloaded from disk after a restart.

Builds run one at a time in a single worker thread (fit already uses every CPU core); queued
builds wait with progress 0. Progress lives in memory only: a restart fails running builds anyway.
"""

from __future__ import annotations

import base64
import io
import logging
import shutil
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image
from sqlalchemy import Engine, and_, func, or_
from sqlmodel import Session, select

from app.core.config import settings
from app.db import BuildJob, ChatMessage, Inspection, ProductRow, ReferenceImage, make_engine
from app.ml.autocrop import crop_box, find_product
from app.ml.base import AnomalyDetector, AnomalyResult
from app.ml.patchcore import PatchCoreDetector, outliers
from app.ml.zeroshot import ZeroShotDetector
from app.schemas.product import (
    BuildJobOut,
    DayStats,
    DefectMap,
    Drift,
    FeedbackResult,
    InspectionOut,
    Product,
    ProductCreate,
    ProductStats,
    ProductStatus,
    ReferenceImageOut,
)

log = logging.getLogger(__name__)


def load_image(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def png_base64(gray: np.ndarray) -> str:
    """Grey PNG (base64) of a [0, 1] map."""
    buf = io.BytesIO()
    Image.fromarray((np.clip(gray, 0, 1) * 255).astype(np.uint8), mode="L").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def calibrated_threshold(
    base: float, false_alarms: list[float], missed: list[float], margin: float = 0.02
) -> tuple[float, str | None]:
    """Move `base` just enough that labelled false alarms pass (score < t) and labelled missed
    defects are caught (score >= t). Conflicting labels: catch the defects, and say so."""
    lo, hi = max(false_alarms, default=None), min(missed, default=None)
    t = base
    if lo is not None:
        t = max(t, lo * (1 + margin))
    if hi is not None:
        t = min(t, hi * (1 - margin))
    if lo is None or hi is None or t > lo:
        return t, None
    if lo < hi:  # margins overlap: split the gap
        return (lo + hi) / 2, None
    return hi, (
        "A photo marked as a false alarm scores as high as a missed defect; "
        "the threshold now catches every missed defect"
    )


Box = tuple[float, float, float, float]
MAX_SKIPPED_REFS = 0.2  # auto-crop: fail the build if more reference photos have no product
HEAT_SIZE = 64  # stored per inspection for the defect map
DRIFT_WINDOW, DRIFT_MIN = 50, 10  # recent inspections compared / needed for a drift verdict
SPOT_CONTRAST = 0.25  # defect map: hottest vs coolest area must differ this much (of max)


def _heat_path(rel: str) -> Path:
    return settings.data_dir / Path(rel).with_suffix(".heat.png")


def _prepare(image: np.ndarray, auto_crop: bool) -> tuple[np.ndarray | None, Box | None]:
    """The picture the detector sees: the whole photo, or the cropped product (None: no product)."""
    if not auto_crop:
        return image, None
    box = find_product(image)
    return (None, None) if box is None else (crop_box(image, box), box)


def _safe_name(filename: str) -> str:
    return Path(filename).name or "image.png"  # drop any client-sent directories


class ProductService:
    def __init__(self) -> None:
        self._engine: Engine | None = None
        self._detectors: dict[str, AnomalyDetector] = {}
        self._progress: dict[int, float] = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="build")
        # product -> (detector, {inspection id: score}): labelled photos re-scored by that model
        self._label_cache: dict[str, tuple[AnomalyDetector, dict[int, float]]] = {}

    def open(self) -> None:
        """(Re)connect to the DB under settings.data_dir. Called on app startup."""
        self._engine = make_engine(settings.data_dir / "vision_qc.db")
        self._detectors = {}
        with self._session() as s:
            # a build thread does not survive a restart
            for row in s.exec(select(ProductRow).where(ProductRow.status == "building")):
                row.status, row.error = ProductStatus.failed, "Build interrupted by server restart"
                s.add(row)
            for job in s.exec(select(BuildJob).where(BuildJob.status == "building")):
                job.status, job.error = ProductStatus.failed, "Interrupted by server restart"
                job.finished_at = datetime.now(UTC)
                s.add(job)
            s.commit()

    def _session(self) -> Session:
        if self._engine is None:
            raise RuntimeError("ProductService.open() was not called")
        return Session(self._engine)

    def _to_schema(self, s: Session, row: ProductRow) -> Product:
        q = select(func.count()).select_from(ReferenceImage)
        q = q.where(ReferenceImage.product_id == row.id)
        n = s.exec(q).one()
        n_new = s.exec(q.where(ReferenceImage.in_model == False)).one()  # noqa: E712
        cover = (
            row.cover_image_id
            or s.exec(
                select(ReferenceImage.id)
                .where(ReferenceImage.product_id == row.id)
                .order_by(ReferenceImage.id)
            ).first()
        )
        return Product(
            **row.model_dump(exclude={"bank_path", "cover_image_id"}),
            num_good_images=n,
            num_new_images=n_new,
            cover_image_id=cover,
        )

    def list_reference_images(self, product_id: str) -> list[ReferenceImageOut]:
        """Newest first; `suspect` = leave-one-out score far above the other photos'."""
        with self._session() as s:
            rows = s.exec(
                select(ReferenceImage)
                .where(ReferenceImage.product_id == product_id)
                .order_by(ReferenceImage.id.desc())
            ).all()
            # confirmed false alarms scored high by definition: not part of the comparison
            pool = [r for r in rows if r.vet_score is not None and r.source_inspection_id is None]
            flags = dict(
                zip([r.id for r in pool], outliers([r.vet_score for r in pool]), strict=True)
            )
            return [
                ReferenceImageOut(
                    **r.model_dump(),
                    suspect=bool(flags.get(r.id, False)),
                    from_history=r.source_inspection_id is not None,
                )
                for r in rows
            ]

    def _discard_model(self, s: Session, row: ProductRow, note: str) -> None:
        """The bank no longer matches the photos: force a full rebuild."""
        if row.bank_path or row.status != ProductStatus.created:
            row.status, row.bank_path, row.error = ProductStatus.created, None, note
        self._detectors.pop(row.id, None)
        for ref in s.exec(select(ReferenceImage).where(ReferenceImage.product_id == row.id)):
            ref.in_model = False
            s.add(ref)

    def delete_reference_image(self, product_id: str, image_id: int) -> Product:
        """Remove one reference photo. If the model used it, the model is dropped (its patches
        are in the bank): inspection pauses until the next build. LookupError: not found."""
        with self._session() as s:
            ref = s.get(ReferenceImage, image_id)
            if ref is None or ref.product_id != product_id:
                raise LookupError("Photo not found")
            row = s.get(ProductRow, product_id)
            if ref.in_model:
                self._discard_model(s, row, "A photo used by the model was deleted: build again")
            if row.cover_image_id == image_id:
                row.cover_image_id = None
            path = settings.data_dir / ref.path
            s.delete(ref)
            s.add(row)
            s.commit()
            path.unlink(missing_ok=True)
            s.refresh(row)
            return self._to_schema(s, row)

    def delete(self, product_id: str) -> None:
        """Remove the product, its rows and its files (photos, inspections, model)."""
        with self._session() as s:
            ids = select(Inspection.id).where(Inspection.product_id == product_id)
            for msg in s.exec(select(ChatMessage).where(ChatMessage.inspection_id.in_(ids))):
                s.delete(msg)  # chat rows reference inspections: delete them first
            for model in (Inspection, ReferenceImage, BuildJob):
                for row in s.exec(select(model).where(model.product_id == product_id)):
                    s.delete(row)
            s.delete(s.get(ProductRow, product_id))
            s.commit()
        self._detectors.pop(product_id, None)
        self._label_cache.pop(product_id, None)
        # product_id comes from the DB (generated hex), so these stay inside the two roots
        shutil.rmtree(settings.data_dir / "products" / product_id, ignore_errors=True)
        shutil.rmtree(settings.models_dir / "products" / product_id, ignore_errors=True)

    def stats(self, product_id: str, tz_offset_minutes: int = 0, bins: int = 20) -> ProductStats:
        """`tz_offset_minutes`: client's offset east of UTC, so days split at local midnight."""
        with self._session() as s:
            threshold = s.get(ProductRow, product_id).threshold
            rows = s.exec(
                select(
                    Inspection.score,
                    Inspection.is_defect,
                    Inspection.feedback,
                    Inspection.created_at,
                ).where(Inspection.product_id == product_id)
            ).all()
            drift = self._drift(s, product_id)
        scores = np.array([r[0] for r in rows], dtype=float)
        bad = np.array([r[1] for r in rows], dtype=bool)
        by_day: dict[str, list] = {}
        shift = timedelta(minutes=tz_offset_minutes)
        for score, is_defect, _, created in rows:
            day = (created.replace(tzinfo=None) + shift).date().isoformat()
            by_day.setdefault(day, []).append((score, is_defect))
        daily = [
            DayStats(
                day=day,
                total=len(v),
                defects=sum(d for _, d in v),
                median_score=float(np.median([sc for sc, _ in v])),
            )
            for day, v in sorted(by_day.items())[-30:]
        ]
        if len(rows):
            edges = np.linspace(0, max(scores.max(), threshold * 1.5), bins + 1)
            ok_hist, _ = np.histogram(scores[~bad], edges)
            defect_hist, _ = np.histogram(scores[bad], edges)
        else:
            edges, ok_hist, defect_hist = np.zeros(0), np.zeros(0, int), np.zeros(0, int)
        return ProductStats(
            total=len(rows),
            defects=int(bad.sum()),
            mean_score=float(scores.mean()) if len(rows) else None,
            threshold=threshold,
            bin_edges=[round(float(e), 4) for e in edges],
            ok_hist=ok_hist.tolist(),
            defect_hist=defect_hist.tolist(),
            false_alarms=sum(r[2] == "false_alarm" for r in rows),
            missed=sum(r[2] == "missed" for r in rows),
            daily=daily,
            drift=drift,
        )

    def list_inspections(self, product_id: str, limit: int, offset: int) -> list[InspectionOut]:
        with self._session() as s:
            rows = s.exec(
                select(Inspection)
                .where(Inspection.product_id == product_id)
                .order_by(Inspection.id.desc())
                .offset(offset)
                .limit(limit)
            ).all()
            added = set(
                s.exec(
                    select(ReferenceImage.source_inspection_id).where(
                        ReferenceImage.product_id == product_id,
                        ReferenceImage.source_inspection_id.is_not(None),
                    )
                ).all()
            )
            chats = dict(
                s.exec(
                    select(ChatMessage.inspection_id, func.count())
                    .where(ChatMessage.inspection_id.in_([r.id for r in rows]))
                    .group_by(ChatMessage.inspection_id)
                ).all()
            )
            return [
                InspectionOut(
                    **r.model_dump(),
                    added_to_references=r.id in added,
                    chat_messages=chats.get(r.id, 0),
                )
                for r in rows
            ]

    def get_inspection(self, product_id: str, inspection_id: int) -> InspectionOut | None:
        with self._session() as s:
            insp = s.get(Inspection, inspection_id)
            if insp is None or insp.product_id != product_id:
                return None
            return self._inspection_out(s, insp)

    def image_path(self, kind: str, image_id: int) -> Path | None:
        """File of a stored reference ('reference') or inspected ('inspection') image."""
        model = {"reference": ReferenceImage, "inspection": Inspection}[kind]
        with self._session() as s:
            row = s.get(model, image_id)
        return settings.data_dir / row.path if row else None

    def create(self, payload: ProductCreate) -> Product:
        row = ProductRow(
            id=uuid.uuid4().hex[:12],
            name=payload.name,
            description=payload.description,
            auto_crop=payload.auto_crop,
            threshold=settings.default_threshold,
        )
        with self._session() as s:
            s.add(row)
            s.commit()
            s.refresh(row)
            return self._to_schema(s, row)

    def list(self) -> list[Product]:
        with self._session() as s:
            rows = s.exec(select(ProductRow).order_by(ProductRow.created_at)).all()
            return [self._to_schema(s, r) for r in rows]

    def get(self, product_id: str) -> Product | None:
        with self._session() as s:
            row = s.get(ProductRow, product_id)
            return self._to_schema(s, row) if row else None

    def add_good_images(self, product_id: str, files: list[tuple[str, bytes]]) -> Product:
        for _, data in files:
            load_image(data)  # validate all before writing anything
        rel_dir = Path("products") / product_id / "good"
        (settings.data_dir / rel_dir).mkdir(parents=True, exist_ok=True)
        with self._session() as s:
            for filename, data in files:
                name = _safe_name(filename)
                rel = rel_dir / f"{uuid.uuid4().hex[:8]}_{name}"
                (settings.data_dir / rel).write_bytes(data)
                s.add(ReferenceImage(product_id=product_id, filename=name, path=rel.as_posix()))
            s.commit()
            return self._to_schema(s, s.get(ProductRow, product_id))

    def update(
        self,
        product_id: str,
        threshold: float | None = None,
        auto_crop: bool | None = None,
        name: str | None = None,
        cover_image_id: int | None = None,
        description: str | None = None,
    ) -> Product:
        """Partial update. Raises ValueError for a cover image of another product."""
        with self._session() as s:
            row = s.get(ProductRow, product_id)
            if name is not None:
                row.name = name.strip()
            if description is not None:
                row.description = description.strip() or None
            if cover_image_id is not None:
                ref = s.get(ReferenceImage, cover_image_id)
                if ref is None or ref.product_id != product_id:
                    raise ValueError("Cover must be one of this product's reference photos")
                row.cover_image_id = cover_image_id
            if threshold is not None:
                row.threshold = threshold
            if auto_crop is not None and auto_crop != row.auto_crop:
                # the bank was built from other pictures
                row.auto_crop = auto_crop
                self._discard_model(s, row, "Auto-crop changed: build the model again")
            s.add(row)
            s.commit()
            s.refresh(row)
            return self._to_schema(s, row)

    def start_build(self, product_id: str, full: bool = False) -> int:
        """Mark the product as building and open a job; returns the job id.

        Fewer than `min_good_images` photos: zero-shot (WinCLIP) from whatever photos exist.
        Otherwise PatchCore: incremental (only images not yet in the model) when a PatchCore
        model is ready and there are new images, unless `full`; else a full rebuild.
        """
        with self._session() as s:
            row = s.get(ProductRow, product_id)
            q = select(func.count()).select_from(ReferenceImage)
            q = q.where(ReferenceImage.product_id == product_id)
            n, n_new = s.exec(q).one(), s.exec(q.where(ReferenceImage.in_model == False)).one()  # noqa: E712
            if n < settings.min_good_images:
                mode = "zero_shot"
            elif (
                not full
                and row.status == ProductStatus.ready
                and row.detector == "patchcore"  # never grow a zero-shot model as a bank
                and row.bank_path
                and n_new
            ):
                mode = "incremental"
            else:
                mode = "full"
            row.status, row.error = ProductStatus.building, None
            job = BuildJob(product_id=product_id, mode=mode)
            s.add_all([row, job])
            s.commit()
            return job.id

    def submit_build(self, job_id: int) -> Future:
        self._progress[job_id] = 0.0
        fut = self._pool.submit(self.build, job_id)
        fut.add_done_callback(lambda f: f.exception() and log.error("build %s crashed", job_id))
        return fut

    def build(self, job_id: int) -> None:
        """Fit (or grow) the detector. Runs in the build worker thread."""
        with self._session() as s:
            job = s.get(BuildJob, job_id)
            product_id, mode = job.product_id, job.mode
            incremental = mode == "incremental"
            row = s.get(ProductRow, product_id)
            bank_path, auto_crop = row.bank_path, row.auto_crop
            q = select(ReferenceImage).where(ReferenceImage.product_id == product_id)
            if incremental:
                q = q.where(ReferenceImage.in_model == False)  # noqa: E712
            # (id, path, counts for the threshold: not a confirmed false alarm)
            refs = [
                (r.id, r.path, r.source_inspection_id is None)
                for r in s.exec(q.order_by(ReferenceImage.path))
            ]

        def progress(f: float) -> None:
            self._progress[job_id] = f

        status, error, detector = ProductStatus.ready, None, _new_detector(mode)
        note = None  # shown on a successful build (e.g. skipped photos)
        try:
            prepared = [
                (ref, _prepare(load_image((settings.data_dir / ref[1]).read_bytes()), auto_crop)[0])
                for ref in refs
            ]
            used = [(ref, img) for ref, img in prepared if img is not None]
            skipped = len(prepared) - len(used)
            if skipped:
                if skipped > MAX_SKIPPED_REFS * len(prepared) or not used:
                    raise ValueError(
                        f"No product found in {skipped} of {len(prepared)} photos: check the "
                        "background is plain and different from the product, or turn auto-crop off"
                    )
                note = f"Skipped {skipped} photo(s) where no product was found"
            refs = [ref for ref, _ in used]
            images = [img for _, img in used]
            calibrate = [c for _, _, c in refs]
            if incremental:
                detector.load(settings.models_dir / bank_path)
                detector.add(images, progress, calibrate)
            else:  # also picks the threshold from held-out good images
                detector.fit(images, progress, calibrate)
            bank_path = (Path("products") / product_id).as_posix()
            detector.save(settings.models_dir / bank_path)
            self._detectors[product_id] = detector
        except Exception as exc:  # noqa: BLE001 - surface any build error to the client
            log.exception("build %s failed", job_id)
            status, error = ProductStatus.failed, str(exc)

        with self._session() as s:
            row, job = s.get(ProductRow, product_id), s.get(BuildJob, job_id)
            job.status, job.error = status, error
            job.num_images, job.finished_at = len(refs), datetime.now(UTC)
            row.status, row.error = status, error or note
            if status == ProductStatus.ready:
                row.detector = "zero_shot" if mode == "zero_shot" else "patchcore"
                # user labels outrank the hold-out estimate: re-apply them on the new model
                try:
                    row.threshold, label_note = self._calibrate(
                        s, product_id, detector, detector.threshold
                    )
                except Exception:  # noqa: BLE001 - never leave the product stuck in "building"
                    log.exception("label calibration after build %s failed", job_id)
                    row.threshold = detector.threshold
                    label_note = "Could not apply your History marks to the threshold"
                row.error = row.error or label_note
                row.bank_path = bank_path
                for (ref_id, _, _), vet in zip(refs, detector.ref_scores, strict=True):
                    ref = s.get(ReferenceImage, ref_id)
                    ref.in_model, ref.vet_score = True, float(vet)
                    s.add(ref)
            elif incremental:  # the previous bank on disk is untouched and still usable
                row.status, row.error = ProductStatus.ready, f"Adding images failed: {error}"
            s.add_all([row, job])
            s.commit()
        self._progress.pop(job_id, None)

    def latest_job(self, product_id: str) -> BuildJobOut | None:
        with self._session() as s:
            job = s.exec(
                select(BuildJob)
                .where(BuildJob.product_id == product_id)
                .order_by(BuildJob.id.desc())
            ).first()
            if job is None:
                return None
            done = 1.0 if job.status == ProductStatus.ready else 0.0
            return BuildJobOut(**job.model_dump(), progress=self._progress.get(job.id, done))

    def _detector(self, s: Session, product_id: str) -> AnomalyDetector:
        row = s.get(ProductRow, product_id)
        detector = self._detectors.get(product_id)
        if detector is None:  # e.g. after a restart
            detector = _new_detector(row.detector)
            detector.load(settings.models_dir / row.bank_path)
            self._detectors[product_id] = detector
        detector.threshold = row.threshold  # DB is the source of truth
        return detector

    def inspect(
        self, product_id: str, data: bytes, filename: str = "image.png", save: bool = True
    ) -> tuple[AnomalyResult | None, Box | None, int | None]:
        """Score one image; `save=False` (e.g. previewing a video frame) skips history.
        Returns (result, crop box, history row id); (None, None, None) when auto-crop finds no
        product (nothing is saved then)."""
        image = load_image(data)
        with self._session() as s:
            picture, box = _prepare(image, s.get(ProductRow, product_id).auto_crop)
            if picture is None:
                return None, None, None
            result = self._detector(s, product_id).predict(picture)
            if not save:
                return result, box, None
            rel = Path("products") / product_id / "inspections"
            rel = rel / f"{uuid.uuid4().hex[:12]}{Path(_safe_name(filename)).suffix or '.png'}"
            (settings.data_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            (settings.data_dir / rel).write_bytes(data)
            heat = (np.clip(result.heatmap, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(heat, mode="L").resize((HEAT_SIZE, HEAT_SIZE), Image.BILINEAR).save(
                _heat_path(rel.as_posix())
            )
            row = Inspection(
                product_id=product_id,
                path=rel.as_posix(),
                score=result.score,
                threshold=s.get(ProductRow, product_id).threshold,
                is_defect=result.is_defect,
            )
            s.add(row)
            s.commit()
            return result, box, row.id

    def score_frames(
        self, product_id: str, frames: list[bytes]
    ) -> tuple[list[float], list[bool], float]:
        """Scores of many video frames in one batched pass (nothing is stored).
        Frames where auto-crop finds no product score 0 with found=False."""
        with self._session() as s:
            auto_crop = s.get(ProductRow, product_id).auto_crop
            pictures = [_prepare(load_image(d), auto_crop)[0] for d in frames]
            found = [p is not None for p in pictures]
            detector = self._detector(s, product_id)
            it = iter(_score_many(detector, [p for p in pictures if p is not None]))
            return [next(it) if f else 0.0 for f in found], found, detector.threshold

    # --- feedback on results (Phase 3) ---

    def _inspection_out(self, s: Session, insp: Inspection) -> InspectionOut:
        added = s.exec(
            select(ReferenceImage.id).where(ReferenceImage.source_inspection_id == insp.id)
        ).first()
        chats = s.exec(
            select(func.count())
            .select_from(ChatMessage)
            .where(ChatMessage.inspection_id == insp.id)
        ).one()
        return InspectionOut(
            **insp.model_dump(), added_to_references=added is not None, chat_messages=chats
        )

    def _calibrate(
        self, s: Session, product_id: str, detector: AnomalyDetector, base: float
    ) -> tuple[float, str | None]:
        """Threshold from `base` adjusted to every labelled inspection, re-scored by `detector`
        (history scores came from older models). Scores are cached per model."""
        labelled = s.exec(
            select(Inspection).where(
                Inspection.product_id == product_id, Inspection.feedback.is_not(None)
            )
        ).all()
        if not labelled:
            return base, None
        cached, scores = self._label_cache.get(product_id, (None, {}))
        if cached is not detector:
            scores = {}
            self._label_cache[product_id] = (detector, scores)
        auto_crop = s.get(ProductRow, product_id).auto_crop
        todo = []
        for insp in labelled:
            if insp.id in scores:
                continue
            try:
                image = load_image((settings.data_dir / insp.path).read_bytes())
            except OSError:  # file gone: the label cannot be used
                continue
            picture = _prepare(image, auto_crop)[0]
            if picture is not None:
                todo.append((insp.id, picture))
        scores.update(
            zip([i for i, _ in todo], _score_many(detector, [p for _, p in todo]), strict=True)
        )
        fa = [scores[i.id] for i in labelled if i.feedback == "false_alarm" and i.id in scores]
        missed = [scores[i.id] for i in labelled if i.feedback == "missed" and i.id in scores]
        return calibrated_threshold(base, fa, missed)

    def set_feedback(
        self, product_id: str, inspection_id: int, label: str | None
    ) -> FeedbackResult:
        """Label one result and re-calibrate the threshold on all labels (when the model is
        ready; otherwise the next build applies them). Calibration starts from the model's own
        threshold, so clearing a label undoes its effect (and replaces a manual threshold, as a
        build does). LookupError: not found; ValueError: label contradicts the verdict."""
        with self._session() as s:
            insp = s.get(Inspection, inspection_id)
            if insp is None or insp.product_id != product_id:
                raise LookupError("Inspection not found")
            if label == "false_alarm" and not insp.is_defect:
                raise ValueError("Only a result flagged as defect can be a false alarm")
            if label == "missed" and insp.is_defect:
                raise ValueError("Only a result that passed can be a missed defect")
            insp.feedback = label
            s.add(insp)
            s.commit()
            row, note = s.get(ProductRow, product_id), None
            if row.status == ProductStatus.ready:
                detector = self._detector(s, product_id)
                auto = getattr(detector, "auto_threshold", lambda: None)()
                base = row.threshold if auto is None else auto
                row.threshold, note = self._calibrate(s, product_id, detector, base)
                s.add(row)
                s.commit()
            s.refresh(insp)
            return FeedbackResult(
                inspection=self._inspection_out(s, insp), threshold=row.threshold, note=note
            )

    def add_inspection_to_references(self, product_id: str, inspection_id: int) -> Product:
        """Copy a confirmed false alarm into the reference photos (next build adds it to the
        bank). LookupError: not found; ValueError: not a false alarm or already added."""
        with self._session() as s:
            insp = s.get(Inspection, inspection_id)
            if insp is None or insp.product_id != product_id:
                raise LookupError("Inspection not found")
            if insp.feedback != "false_alarm":
                raise ValueError("Mark the result as a false alarm first")
            if self._inspection_out(s, insp).added_to_references:
                raise ValueError("Already added to the reference photos")
            src = Path(insp.path)
            rel = Path("products") / product_id / "good" / f"{uuid.uuid4().hex[:8]}_{src.name}"
            (settings.data_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(settings.data_dir / src, settings.data_dir / rel)
            s.add(
                ReferenceImage(
                    product_id=product_id,
                    filename=f"history-{inspection_id}{src.suffix}",
                    path=rel.as_posix(),
                    source_inspection_id=inspection_id,
                )
            )
            s.commit()
            return self._to_schema(s, s.get(ProductRow, product_id))

    # --- monitoring (Phase 3) ---

    def _drift(self, s: Session, product_id: str) -> Drift | None:
        """Lower quartile of recent scores vs. held-out good photos of the current model.
        A lighting/camera change lifts every score; defects only lift the top, so the quartile
        ignores them unless 3 in 4 photos are defective. Only inspections since the last
        successful build count (older ones were scored by another model)."""
        row = s.get(ProductRow, product_id)
        if row.status != ProductStatus.ready or not row.bank_path:
            return None
        # baseline: leave-one-out scores of all reference photos (same scale as hold-out
        # scores, but 20-200 of them instead of a handful), minus suspects and false alarms
        vets = np.array(
            s.exec(
                select(ReferenceImage.vet_score).where(
                    ReferenceImage.product_id == product_id,
                    ReferenceImage.in_model == True,  # noqa: E712
                    ReferenceImage.vet_score.is_not(None),
                    ReferenceImage.source_inspection_id.is_(None),
                )
            ).all()
        )
        hold = vets[~outliers(vets)]
        if len(hold) < 5:  # built before Phase 3: fall back to the held-out photos
            hold = getattr(self._detector(s, product_id), "hold_scores", np.zeros(0))
        if len(hold) == 0:
            return None
        built = s.exec(
            select(BuildJob.finished_at)
            .where(BuildJob.product_id == product_id, BuildJob.status == ProductStatus.ready)
            .order_by(BuildJob.id.desc())
        ).first()
        q = select(Inspection.score).where(Inspection.product_id == product_id)
        if built is not None:
            q = q.where(Inspection.created_at >= built)
        recent = s.exec(q.order_by(Inspection.id.desc()).limit(DRIFT_WINDOW)).all()
        mean = float(np.mean(hold))
        std = float(np.std(hold, ddof=1)) if len(hold) > 1 else 0.0
        # threshold = mean + 3 std: alert halfway there; floor for near-identical photos
        alert = mean + 1.5 * max(std, 0.05 * mean)
        low = float(np.percentile(recent, 25)) if recent else None
        if len(recent) < DRIFT_MIN:
            status = "not_enough_data"
        else:
            status = "drift" if low > alert else "ok"
        return Drift(
            status=status,
            recent=len(recent),
            needed=DRIFT_MIN,
            recent_low=low,
            baseline_mean=mean,
            alert_above=alert,
        )

    def defect_map(self, product_id: str) -> DefectMap:
        """Mean stored heatmap over defects (flagged and not called a false alarm, or missed),
        scaled so the hottest spot is 1."""
        with self._session() as s:
            paths = s.exec(
                select(Inspection.path).where(
                    Inspection.product_id == product_id,
                    or_(
                        and_(
                            Inspection.is_defect == True,  # noqa: E712
                            or_(
                                Inspection.feedback.is_(None),
                                Inspection.feedback != "false_alarm",
                            ),
                        ),
                        Inspection.feedback == "missed",
                    ),
                )
            ).all()
        maps = []
        for h in map(_heat_path, paths):
            if h.is_file():  # inspections from before Phase 3 have no heatmap
                with Image.open(h) as im:  # close it: Windows can't delete open files
                    maps.append(np.asarray(im, dtype=np.float32) / 255)
        if not maps:
            return DefectMap(count=0, png_base64="")
        mean = np.mean(maps, axis=0)
        lo, hi = float(mean.min()), float(mean.max())
        # spread-out maps (e.g. zero-shot) are hot everywhere: no spot stands out, say so
        if hi - lo < SPOT_CONTRAST * max(hi, 1e-6):
            return DefectMap(count=len(maps), png_base64="", spread=True)
        # min-max: only areas hotter than the rest light up (dividing by max lit up everything)
        return DefectMap(
            count=len(maps),
            png_base64=png_base64((mean - lo) / (hi - lo)),
            photo_jpeg_base64=self._model_view(product_id),
        )

    def _model_view(self, product_id: str) -> str:
        """The cover photo as the detector sees it (auto-cropped if on, squared), JPEG base64:
        the heatmaps are in this frame, so it lines up with them for every product."""
        product = self.get(product_id)
        if product is None or product.cover_image_id is None:
            return ""
        try:
            image = load_image(self.image_path("reference", product.cover_image_id).read_bytes())
        except (OSError, AttributeError):  # file or row gone
            return ""
        picture = _prepare(image, product.auto_crop)[0]
        if picture is None:  # auto-crop found no product in the cover photo
            return ""
        buf = io.BytesIO()
        Image.fromarray(picture).resize((256, 256), Image.BILINEAR).save(buf, "JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode()


def _new_detector(kind: str) -> AnomalyDetector:
    """Detector for a build mode (full / incremental / zero_shot) or a product's `detector`."""
    return ZeroShotDetector() if kind == "zero_shot" else PatchCoreDetector()


def _score_many(detector: AnomalyDetector, pictures: list[np.ndarray]) -> list[float]:
    if not pictures:
        return []
    if isinstance(detector, (PatchCoreDetector, ZeroShotDetector)):  # batched
        return detector.score(pictures)[0].tolist()
    return [detector.predict(p).score for p in pictures]


product_service = ProductService()
