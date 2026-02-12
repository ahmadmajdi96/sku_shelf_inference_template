from __future__ import annotations
from typing import Any, Dict
from io import BytesIO
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

from app.core.config import settings
from .production import run_production
from .detector import GridDetector
from .classifier import ColorSKUClassifier, default_palette
from .utils import rel_or_abs, shelf_summary


def _save_input_image(job_id: str, image_bytes: bytes, image_name: str | None) -> Path:
    job_root = Path(settings.jobs_dir) / job_id
    input_dir = job_root / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    name = image_name or "input.jpg"
    name = Path(name).name
    suffix = Path(name).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        name = f"{Path(name).stem or 'input'}.jpg"

    image_path = input_dir / name
    with Image.open(BytesIO(image_bytes)) as img:
        img = img.convert("RGB")
        if image_path.suffix.lower() in {".jpg", ".jpeg"}:
            img.save(image_path, quality=92, optimize=True)
        else:
            img.save(image_path)
    return image_path


def _run_synthetic(job_id: str, image_bytes: bytes, image_name: str | None) -> Dict[str, Any]:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode image")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    detector = GridDetector(rows=3, cols=6, padding=12)
    clf = ColorSKUClassifier(default_palette(num_skus=50))
    boxes = detector.detect(rgb)

    objects = []
    for idx, box in enumerate(boxes, start=1):
        crop = rgb[box.y1:box.y2, box.x1:box.x2]
        preds = clf.predict(crop, topk=1)
        pred = preds[0]
        objects.append({
            "label": "synthetic",
            "class_id": 0,
            "confidence": float(pred.score),
            "bbox": [box.x1, box.y1, box.x2, box.y2],
            "crop": None,
            "crop_rel": None,
            "pred_label": pred.label,
            "pred_confidence": float(pred.score),
        })

    image_path = _save_input_image(job_id, image_bytes, image_name)
    job_root = Path(settings.jobs_dir) / job_id
    shelves = shelf_summary(objects)

    return {
        "job_id": job_id,
        "status": "SUCCEEDED",
        "total_images": 1,
        "images": [
            {
                "image": str(image_path),
                "image_rel": rel_or_abs(image_path, job_root),
                "annotated": None,
                "annotated_rel": None,
                "objects": objects,
                "shelves": shelves,
                "planogram": None,
                "compliance": None,
            }
        ],
    }


def run_pipeline(job_id: str, image_bytes: bytes, image_name: str | None) -> Dict[str, Any]:
    if settings.pipeline_mode == "synthetic":
        return _run_synthetic(job_id, image_bytes, image_name)
    return run_production(job_id, image_bytes, image_name)
