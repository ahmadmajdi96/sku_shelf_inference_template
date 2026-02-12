from __future__ import annotations
import traceback
from celery.utils.log import get_task_logger
from sqlalchemy.orm import Session

from app.worker.celery_app import celery_app
from app.core.db import SessionLocal
from app.core.models import Job
from app.core.storage import get_bytes
from app.pipeline.runner import run_pipeline

log = get_task_logger(__name__)

@celery_app.task(name="run_job")
def run_job(job_id: str) -> None:
    db: Session = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if not job:
            log.error("Job not found: %s", job_id)
            return
        if job.status in ("DONE", "FAILED"):
            return

        job.status = "RUNNING"
        db.commit()

        image_bytes = get_bytes(job.image_key)
        image_name = str(job.image_key).split("/")[-1]
        result = run_pipeline(job_id, image_bytes, image_name)

        job.status = "SUCCEEDED"
        job.result = result
        job.error = None
        db.commit()
    except Exception:
        tb = traceback.format_exc()
        log.exception("Job failed: %s", job_id)
        job = db.get(Job, job_id)
        if job:
            job.status = "FAILED"
            job.error = tb
            db.commit()
    finally:
        db.close()
