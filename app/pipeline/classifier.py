from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, List
import numpy as np

@dataclass
class Pred:
    label: str
    score: float

class ColorSKUClassifier:
    def __init__(self, sku_palette: Dict[str, Tuple[int,int,int]]):
        self.palette = sku_palette
        self.labels = list(sku_palette.keys())
        self.colors = np.array([sku_palette[k] for k in self.labels], dtype=np.float32)

    def predict(self, crop_rgb: np.ndarray, topk: int = 5) -> List[Pred]:
        mean = crop_rgb.reshape(-1, 3).mean(axis=0).astype(np.float32)
        d = np.linalg.norm(self.colors - mean[None, :], axis=1)
        idx = np.argsort(d)[:topk]
        preds: List[Pred] = []
        for i in idx:
            score = float(1.0 / (1.0 + d[i]))
            preds.append(Pred(label=self.labels[i], score=score))
        return preds

def default_palette(num_skus: int = 50, seed: int = 42) -> Dict[str, Tuple[int,int,int]]:
    rng = np.random.default_rng(seed)
    pal: Dict[str, Tuple[int,int,int]] = {}
    for i in range(num_skus):
        r, g, b = rng.integers(40, 240, size=3)
        pal[f"sku_{i:03d}"] = (int(r), int(g), int(b))
    return pal
