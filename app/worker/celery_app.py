from __future__ import annotations
from celery import Celery
from celery.signals import worker_process_init
from app.core.config import settings
from app.pipeline.models import get_store

celery_app = Celery("sku_worker", broker=settings.celery_broker_url, backend=settings.celery_result_backend)
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)

celery_app.autodiscover_tasks(["app.worker"])


@worker_process_init.connect
def _load_models_on_startup(**_kwargs) -> None:
    # Preload models in each worker process to minimize first-task latency.
    get_store()
