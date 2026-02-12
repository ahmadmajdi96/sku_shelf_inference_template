from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

from app.core.config import settings
from .mobilenet import LitClassifier


@dataclass
class ModelStore:
    yolo: Any
    clf: torch.nn.Module
    classes: list[str]
    device: torch.device
    image_size: tuple[int, int]


def _resolve_device() -> torch.device:
    if settings.torch_device:
        return torch.device(settings.torch_device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_classes(path: str) -> list[str]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    classes = obj.get("classes") if isinstance(obj, dict) else None
    if not isinstance(classes, list) or not classes:
        raise RuntimeError(f"Invalid classes file: {path}")
    return [str(x) for x in classes]


_STORE: ModelStore | None = None


def load_models() -> ModelStore:
    device = _resolve_device()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    torch.set_grad_enabled(False)

    yolo = YOLO(settings.yolo_weights_path)
    try:
        yolo.fuse()
    except Exception:
        pass

    clf = LitClassifier.load_from_checkpoint(
        settings.mobilenet_ckpt_path,
        map_location=device,
        pretrained=False,
    )
    clf.eval().to(device)

    classes = _load_classes(settings.mobilenet_classes_path)

    image_size = (settings.mobilenet_image_size, settings.mobilenet_image_size)

    return ModelStore(
        yolo=yolo,
        clf=clf,
        classes=classes,
        device=device,
        image_size=image_size,
    )


def get_store() -> ModelStore:
    global _STORE
    if _STORE is None:
        _STORE = load_models()
    return _STORE
