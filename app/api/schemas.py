from __future__ import annotations
from pydantic import BaseModel, ConfigDict

class JobCreateResponse(BaseModel):
    job_id: str

class JobStatusResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    job_id: str
    status: str
    total_images: int | None = None
    images: list[dict] | None = None
    error: str | None = None
