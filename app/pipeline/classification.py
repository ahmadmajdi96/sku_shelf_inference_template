from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from app.core.config import settings
from .models import ModelStore
from .utils import rel_or_abs, sanitize_label


def _preprocess_pil(img: Image.Image, size: tuple[int, int]) -> torch.Tensor:
    target_h, target_w = size
    max_size = max(target_h, target_w)

    w, h = img.size
    scale = max_size / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    img = img.resize((new_w, new_h), Image.BILINEAR)

    pad_w = max(target_w - new_w, 0)
    pad_h = max(target_h - new_h, 0)
    if pad_w > 0 or pad_h > 0:
        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top
        img = ImageOps.expand(img, border=(left, top, right, bottom), fill=0)

    w, h = img.size
    left = max(0, (w - target_w) // 2)
    top = max(0, (h - target_h) // 2)
    img = img.crop((left, top, left + target_w, top + target_h))

    arr = np.asarray(img).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr).unsqueeze(0)


def classify_crops(store: ModelStore, objects: list[dict], job_root: Path, crops_root: Path) -> list[dict]:
    tensors = []
    indices = []

    for idx, obj in enumerate(objects):
        crop_path = Path(obj.get("crop", ""))
        if not crop_path.exists():
            obj["pred_label"] = "UNKNOWN"
            obj["pred_confidence"] = 0.0
            continue
        with Image.open(crop_path) as img:
            img = img.convert("RGB")
            tensor = _preprocess_pil(img, store.image_size)
        tensors.append(tensor)
        indices.append(idx)

        if not tensors:
            return objects

    batch = torch.cat(tensors, dim=0).to(store.device)
    with torch.inference_mode():
        logits = store.clf(batch)
        probs = torch.softmax(logits, dim=1)
        confs, preds = torch.max(probs, dim=1)

    for i, obj_idx in enumerate(indices):
        conf = float(confs[i].detach().cpu().item())
        pred_idx = int(preds[i].detach().cpu().item())
        label = store.classes[pred_idx] if 0 <= pred_idx < len(store.classes) else "UNKNOWN"
        if conf < settings.classifier_min_conf:
            label = "UNKNOWN"
        label_str = str(label)
        objects[obj_idx]["pred_label"] = label_str
        objects[obj_idx]["pred_confidence"] = conf
        crop_path = Path(objects[obj_idx].get("crop", ""))
        if crop_path.exists():
            label_dir = crops_root / sanitize_label(label_str or "UNKNOWN")
            label_dir.mkdir(parents=True, exist_ok=True)
            new_name = f"{crop_path.stem}_{sanitize_label(label_str or 'UNKNOWN')}{crop_path.suffix}"
            new_path = label_dir / new_name
            if new_path != crop_path:
                try:
                    crop_path.replace(new_path)
                except Exception:
                    # If rename fails, keep original
                    new_path = crop_path
            objects[obj_idx]["crop"] = str(new_path)
            objects[obj_idx]["crop_rel"] = rel_or_abs(new_path, job_root)

    return objects
