from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.core.config import settings
from .models import ModelStore
from .utils import clamp_box, rel_or_abs, sanitize_label


def segment_image(store: ModelStore, image_path: Path, crops_dir: Path, job_root: Path) -> tuple[list[dict], dict]:
    results = store.yolo.predict(
        source=str(image_path),
        conf=settings.yolo_conf,
        iou=settings.yolo_iou,
        imgsz=settings.yolo_imgsz,
        max_det=settings.yolo_max_det,
        device=str(store.device),
        verbose=False,
    )
    res = results[0]
    names = res.names or {}

    with Image.open(image_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        objects = []
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes
            for obj_idx in range(len(boxes)):
                box = boxes[obj_idx]
                xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = clamp_box(xyxy[0], xyxy[1], xyxy[2], xyxy[3], w, h)
                conf = float(box.conf[0]) if box.conf is not None else 0.0
                cls_id = int(box.cls[0]) if box.cls is not None else -1
                label = names.get(cls_id, str(cls_id))

                crop = img.crop((x1, y1, x2, y2))
                label_safe = sanitize_label(str(label))
                crop_name = f"{image_path.stem}_obj{obj_idx + 1:03d}_{label_safe}.jpg"
                crop_path = crops_dir / crop_name
                crop_path.parent.mkdir(parents=True, exist_ok=True)
                crop.save(crop_path, quality=92, optimize=True)

                objects.append({
                    "label": str(label),
                    "class_id": cls_id,
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2],
                    "crop": str(crop_path),
                    "crop_rel": rel_or_abs(crop_path, job_root),
                })

    annotated_info = {
        "annotated": None,
        "annotated_rel": None,
    }
    return objects, annotated_info
