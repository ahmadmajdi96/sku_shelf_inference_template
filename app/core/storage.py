from __future__ import annotations
from io import BytesIO
from minio import Minio
from .config import settings

_client = Minio(
    endpoint=settings.minio_endpoint,
    access_key=settings.minio_access_key,
    secret_key=settings.minio_secret_key,
    secure=settings.minio_secure,
)

def ensure_bucket() -> None:
    if not _client.bucket_exists(settings.minio_bucket):
        _client.make_bucket(settings.minio_bucket)

def put_bytes(key: str, data: bytes, content_type: str) -> None:
    ensure_bucket()
    _client.put_object(
        bucket_name=settings.minio_bucket,
        object_name=key,
        data=BytesIO(data),
        length=len(data),
        content_type=content_type,
    )

def get_bytes(key: str) -> bytes:
    ensure_bucket()
    resp = _client.get_object(settings.minio_bucket, key)
    try:
        return resp.read()
    finally:
        resp.close()
        resp.release_conn()
