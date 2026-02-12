from __future__ import annotations
import os
from pydantic import BaseModel

class Settings(BaseModel):
    env: str = os.getenv("ENV", "dev")
    minio_endpoint: str = os.getenv("MINIO_ENDPOINT", "localhost:9000")
    minio_access_key: str = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    minio_secret_key: str = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    minio_bucket: str = os.getenv("MINIO_BUCKET", "images")
    minio_secure: bool = os.getenv("MINIO_SECURE", "false").lower() == "true"

    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    celery_broker_url: str = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
    celery_result_backend: str = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")

    database_url: str = os.getenv("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/sku")

    pipeline_mode: str = os.getenv("PIPELINE_MODE", "production")

    models_dir: str = os.getenv("MODELS_DIR", "/models")
    jobs_dir: str = os.getenv("JOBS_DIR", "/jobs")

    yolo_weights_path: str = os.getenv("YOLO_WEIGHTS_PATH", "/models/yolo_best.pt")
    mobilenet_ckpt_path: str = os.getenv("MOBILENET_CKPT_PATH", "/models/best-v2.ckpt")
    mobilenet_classes_path: str = os.getenv("MOBILENET_CLASSES_PATH", "/models/classes.json")
    mobilenet_image_size: int = int(os.getenv("MOBILENET_IMAGE_SIZE", "224"))
    classifier_min_conf: float = float(os.getenv("CLASSIFIER_MIN_CONF", "0.5"))

    yolo_conf: float = float(os.getenv("YOLO_CONF", "0.25"))
    yolo_iou: float = float(os.getenv("YOLO_IOU", "0.7"))
    yolo_imgsz: int = int(os.getenv("YOLO_IMGSZ", "640"))
    yolo_max_det: int = int(os.getenv("YOLO_MAX_DET", "300"))

    shelf_gap_ratio: float = float(os.getenv("SHELF_GAP_RATIO", "0.6"))
    shelf_gap_min_px: int = int(os.getenv("SHELF_GAP_MIN_PX", "40"))

    torch_device: str | None = os.getenv("TORCH_DEVICE", None)

settings = Settings()
