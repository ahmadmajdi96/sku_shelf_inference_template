from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from app.pipeline.classifier import default_palette

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--gt", type=str, required=True)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--pad", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    palette = default_palette(num_skus=50, seed=42)

    img = Image.new("RGB", (args.w, args.h), (18, 18, 18))
    draw = ImageDraw.Draw(img)

    cell_w = (args.w - (args.pad * (args.cols + 1))) // args.cols
    cell_h = (args.h - (args.pad * (args.rows + 1))) // args.rows

    facings = []
    sku_labels = list(palette.keys())
    for r in range(args.rows):
        for c in range(args.cols):
            x1 = args.pad + c * (cell_w + args.pad)
            y1 = args.pad + r * (cell_h + args.pad)
            x2 = x1 + cell_w
            y2 = y1 + cell_h
            sku = sku_labels[int(rng.integers(0, len(sku_labels)))]
            color = palette[sku]
            draw.rectangle([x1, y1, x2, y2], fill=color)
            stripe = (255-color[0], 255-color[1], 255-color[2])
            draw.rectangle([x1+10, y1+10, x1+30, y2-10], fill=stripe)
            facings.append({"sku": sku, "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    img.save(args.out)

    gt = {"rows": args.rows, "cols": args.cols, "pad": args.pad, "facings": facings}
    Path(args.gt).parent.mkdir(parents=True, exist_ok=True)
    Path(args.gt).write_text(json.dumps(gt, indent=2), encoding="utf-8")
    print(f"Wrote: {args.out}")
    print(f"Wrote: {args.gt}")

if __name__ == "__main__":
    main()
