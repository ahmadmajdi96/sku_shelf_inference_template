from __future__ import annotations
import uuid
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.db import SessionLocal
from app.core.models import Job
from app.core.storage import put_bytes
from app.worker.tasks import run_job
from app.pipeline.runner import run_pipeline
from app.pipeline.models import get_store
from app.core.config import settings
from .schemas import JobCreateResponse, JobStatusResponse

app = FastAPI(title="SKU Shelf Inference API", version="1.0.0")


@app.on_event("startup")
def _warm_models() -> None:
    if settings.pipeline_mode != "synthetic":
        try:
            get_store()
        except Exception:
            # Don't block startup; worker will still load models.
            pass

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/v1/jobs", response_model=JobCreateResponse | JobStatusResponse)
async def create_job(file: UploadFile = File(...), sync: bool = False, db: Session = Depends(get_db)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    job_id = uuid.uuid4().hex
    key = f"{job_id}/{file.filename}"
    put_bytes(key, data, file.content_type or "application/octet-stream")

    job = Job(id=job_id, status="QUEUED", image_key=key, result=None, error=None)
    db.add(job)
    db.commit()

    if sync:
        try:
            job.status = "RUNNING"
            db.commit()
            result = run_pipeline(job_id, data, file.filename)
            job.status = "SUCCEEDED"
            job.result = result
            job.error = None
            db.commit()
            return result
        except Exception as exc:
            job.status = "FAILED"
            job.error = str(exc)
            db.commit()
            return JobStatusResponse(job_id=job_id, status="FAILED", error=str(exc))
    else:
        run_job.delay(job_id)
        return JobCreateResponse(job_id=job_id)

@app.get("/v1/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status in ("SUCCEEDED", "DONE") and isinstance(job.result, dict):
        return job.result
    return JobStatusResponse(job_id=job.id, status=job.status, error=job.error)
