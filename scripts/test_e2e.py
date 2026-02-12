from __future__ import annotations
import argparse, json, time
from pathlib import Path
import requests

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", type=str, default="http://localhost:8888")
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--gt", type=str, required=True)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    img_path = Path(args.image)
    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))

    with img_path.open("rb") as f:
        r = requests.post(f"{args.api}/v1/jobs", files={"file": (img_path.name, f, "image/png")})
    r.raise_for_status()
    job_id = r.json()["job_id"]
    print("Job:", job_id)

    t0 = time.time()
    while True:
        jr = requests.get(f"{args.api}/v1/jobs/{job_id}")
        jr.raise_for_status()
        obj = jr.json()
        if obj["status"] in ("DONE", "FAILED"):
            break
        if time.time() - t0 > args.timeout:
            raise SystemExit("Timeout waiting for job")
        time.sleep(0.5)

    if obj["status"] == "FAILED":
        print(obj["error"])
        raise SystemExit(1)

    result = obj.get("result") or obj
    if "facings" in result:
        preds = [f["top1"]["sku"] for f in result["facings"]]
        truth = [f["sku"] for f in gt["facings"]]
    else:
        images = result.get("images") or []
        objects = images[0].get("objects") if images else []
        preds = [o.get("pred_label") for o in objects]
        truth = [f["sku"] for f in gt["facings"]]
    correct = sum(int(p == t) for p, t in zip(preds, truth))
    total = len(truth)
    acc = correct / max(1, total)
    print(f"Facings: {total} | Top1 acc: {acc:.3f} ({correct}/{total})")
    if "sos" in result:
        print(f"Unique predicted SKUs: {len(result['sos'])}")

if __name__ == "__main__":
    main()
