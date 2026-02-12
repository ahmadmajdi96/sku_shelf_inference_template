# SKU Shelf Inference Template (No Training Required)

Production-style inference service template:

- Upload image -> store in **MinIO**
- Enqueue job in **Redis**
- Background **Celery** worker processes image
- Results stored in **Postgres**
- Includes **synthetic test scenario** that works **without training**:
  - Generates shelf images with colored "products"
  - Deterministic Color SKU Classifier identifies SKUs by color
  - Grid Detector finds facings

## Quickstart
```bash
docker compose up -d --build
docker compose exec api alembic upgrade head
docker compose exec api python scripts/generate_synthetic.py --out /tmp/shelf.png --gt /tmp/gt.json
docker compose exec api python scripts/test_e2e.py --image /tmp/shelf.png --gt /tmp/gt.json
```
For the synthetic test flow, set `PIPELINE_MODE=synthetic` in your `.env`.

API:
- POST /v1/jobs
- GET  /v1/jobs/{job_id}

Production mode (YOLOv8 + MobileNet Lightning) loads models at worker startup:
- Configure paths in `.env.example` (or your `.env`)
- Mount `./models` to `/models` and `./jobs` to `/jobs` (already in docker-compose)
- Output JSON follows the `job_id/status/total_images/images[...]` structure
