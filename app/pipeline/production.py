from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

from app.core.config import settings
from .models import get_store
from .segmentation import segment_image
from .classification import classify_crops
from .utils import rel_or_abs, shelf_summary


def _safe_image_name(name: str | None) -> str:
    if not name:
        return "input.jpg"
    base = Path(name).name
    suffix = Path(base).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        return f"{Path(base).stem or 'input'}.jpg"
    return base


def _save_input_image(image_bytes: bytes, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(BytesIO(image_bytes)) as img:
        img = img.convert("RGB")
        if dst.suffix.lower() in {".jpg", ".jpeg"}:
            img.save(dst, quality=92, optimize=True)
        else:
            img.save(dst)


def run_production(job_id: str, image_bytes: bytes, image_name: str | None) -> dict:
    store = get_store()

    job_root = Path(settings.jobs_dir) / job_id
    input_dir = job_root / "input"
    crops_dir = job_root / "crops"
    input_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    safe_name = _safe_image_name(image_name)
    image_path = input_dir / safe_name
    _save_input_image(image_bytes, image_path)

    objects, _annotated = segment_image(store, image_path, crops_dir, job_root)
    objects = classify_crops(store, objects, job_root, crops_dir)
    shelves = shelf_summary(objects)

    annotated_dir = job_root / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = annotated_dir / f"{image_path.stem}_annotated.jpg"
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            draw = ImageDraw.Draw(img)
            for obj in objects:
                x1, y1, x2, y2 = obj.get("bbox", [0, 0, 0, 0])
                label = str(obj.get("pred_label") or "UNKNOWN")
                conf = float(obj.get("pred_confidence") or 0.0)
                text = f"{label} {conf:.2f}"
                draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
                draw.text((x1 + 3, max(0, y1 - 12)), text, fill=(0, 255, 0))
            img.save(annotated_path, quality=92, optimize=True)
        annotated = {
            "annotated": str(annotated_path),
            "annotated_rel": rel_or_abs(annotated_path, job_root),
        }
    except Exception as exc:
        print(f"annotation save failed for {image_path}: {exc}")
        annotated = {"annotated": None, "annotated_rel": None}

    results = {
        "job_id": job_id,
        "status": "SUCCEEDED",
        "total_images": 1,
        "images": [
            {
                "image": str(image_path),
                "image_rel": rel_or_abs(image_path, job_root),
                "annotated": annotated.get("annotated"),
                "annotated_rel": annotated.get("annotated_rel"),
                "objects": objects,
                "shelves": shelves,
                "planogram": None,
                "compliance": None,
            }
        ],
    }
    return results
