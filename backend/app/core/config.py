from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """App settings, read from environment variables / `.env` (prefix VQC_)."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="VQC_", extra="ignore")

    app_name: str = "Vision QC"
    api_prefix: str = "/api"
    cors_origins: list[str] = ["http://localhost:5173"]

    # Where trained detectors (memory banks / ONNX) and product images live
    models_dir: Path = PROJECT_ROOT / "models"
    data_dir: Path = PROJECT_ROOT / "data"
    backbone_path: Path = PROJECT_ROOT / "models" / "backbone" / "wide_resnet50_l23.onnx"
    # WinCLIP graphs + prompt embeddings from notebook 03 (products with < min_good_images)
    zeroshot_dir: Path = PROJECT_ROOT / "models" / "zeroshot"

    # Defect description + chat (Gemini); off without a key. Photos are sent to Google.
    ai_enabled: bool = True
    gemini_api_key: str | None = None
    # stable Flash-Lite: image input + structured output, cheapest; 3.6/3.8-flash were often
    # overloaded (503) on the free tier (2026-11-25)
    gemini_model: str = "gemini-3.5-flash-lite"
    ai_chat_max_messages: int = 20  # user questions per inspection (cost cap)

    max_upload_mb: int = 20  # per file; larger uploads get 413
    log_level: str = "INFO"

    # Inspection defaults
    min_good_images: int = 20
    default_threshold: float = 0.5


settings = Settings()
