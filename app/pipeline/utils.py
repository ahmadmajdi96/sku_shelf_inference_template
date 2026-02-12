from __future__ import annotations

from pathlib import Path

from app.core.config import settings


def rel_or_abs(path: Path, job_root: Path) -> str:
    try:
        return str(path.relative_to(job_root))
    except Exception:
        return str(path)


def sanitize_label(label: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in label)


def clamp_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[int, int, int, int]:
    x1i = max(0, min(int(x1), w - 1))
    y1i = max(0, min(int(y1), h - 1))
    x2i = max(0, min(int(x2), w - 1))
    y2i = max(0, min(int(y2), h - 1))
    if x2i <= x1i:
        x2i = min(w - 1, x1i + 1)
    if y2i <= y1i:
        y2i = min(h - 1, y1i + 1)
    return x1i, y1i, x2i, y2i


def shelf_summary(objects: list[dict]) -> dict:
    if not objects:
        return {"shelves": [], "total_known": 0, "total_unknown": 0, "total_objects": 0}

    centers = []
    heights = []
    for obj in objects:
        x1, y1, x2, y2 = obj.get("bbox", [0, 0, 0, 0])
        centers.append(((y1 + y2) / 2.0, obj))
        heights.append(max(1.0, (y2 - y1)))

    centers.sort(key=lambda x: x[0])
    median_h = sorted(heights)[len(heights) // 2]
    gap_thresh = max(settings.shelf_gap_min_px, median_h * settings.shelf_gap_ratio)

    shelves = []
    current = []
    last_y = None
    for y, obj in centers:
        if last_y is None or (y - last_y) <= gap_thresh:
            current.append((y, obj))
        else:
            shelves.append(current)
            current = [(y, obj)]
        last_y = y
    if current:
        shelves.append(current)

    shelf_rows = []
    total_known = 0
    total_unknown = 0
    total_objects = 0
    for idx, shelf in enumerate(shelves, start=1):
        ys = [y for y, _ in shelf]
        objs = [o for _, o in shelf]
        objs_sorted = sorted(
            objs,
            key=lambda o: ((o.get("bbox", [0, 0, 0, 0])[0] + o.get("bbox", [0, 0, 0, 0])[2]) / 2.0),
        )
        for i, obj in enumerate(objs_sorted, start=1):
            obj["shelf_index"] = idx
            obj["index_in_shelf"] = i
        classes_left_to_right = [str(o.get("pred_label") or "UNKNOWN") for o in objs_sorted]
        known = [o for o in objs if (o.get("pred_label") or "").upper() != "UNKNOWN"]
        unknown = [o for o in objs if (o.get("pred_label") or "").upper() == "UNKNOWN"]
        class_counts = {}
        for o in known:
            label = str(o.get("pred_label") or "UNKNOWN")
            class_counts[label] = class_counts.get(label, 0) + 1
        shelf_rows.append({
            "shelf_index": idx,
            "y_center_min": min(ys),
            "y_center_max": max(ys),
            "total_objects": len(objs),
            "known_count": len(known),
            "unknown_count": len(unknown),
            "class_counts": class_counts,
            "classes_left_to_right": classes_left_to_right,
        })
        total_known += len(known)
        total_unknown += len(unknown)
        total_objects += len(objs)

    return {
        "shelves": shelf_rows,
        "total_known": total_known,
        "total_unknown": total_unknown,
        "total_objects": total_objects,
    }
