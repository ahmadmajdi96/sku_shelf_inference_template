from __future__ import annotations
from dataclasses import dataclass
from typing import List
import numpy as np

@dataclass
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 1.0

class GridDetector:
    def __init__(self, rows: int, cols: int, padding: int):
        self.rows = rows
        self.cols = cols
        self.padding = padding

    def detect(self, img: np.ndarray) -> List[Box]:
        h, w = img.shape[:2]
        pad = self.padding
        cell_w = (w - (pad * (self.cols + 1))) // self.cols
        cell_h = (h - (pad * (self.rows + 1))) // self.rows
        boxes: List[Box] = []
        for r in range(self.rows):
            for c in range(self.cols):
                x1 = pad + c * (cell_w + pad)
                y1 = pad + r * (cell_h + pad)
                x2 = x1 + cell_w
                y2 = y1 + cell_h
                boxes.append(Box(x1, y1, x2, y2, 1.0))
        return boxes
