"""Loopback-only API for tooling/tests. No JWT, no tenant, no central gallery."""
from __future__ import annotations

import base64
import binascii
import io
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, Request
from PIL import Image
from pydantic import BaseModel, Field

from app.pipeline import FrameError
from app.vision.registry import models_payload

router = APIRouter()


class InferRequest(BaseModel):
    image_base64: str
    detector_id: str | None = None
    embedder_id: str | None = None
    short_side: int | None = Field(default=None, ge=64, le=2048)


class CacheLookupRequest(BaseModel):
    embedding: list[float]
    tenant_id: str
    model_id: str
    dim: int
    gallery_version: int
    threshold: float | None = None
    preprocess_signature: str | None = None


class CacheClearRequest(BaseModel):
    tenant_id: str | None = None
    model_id: str | None = None


def _decode_frame(request: Request, encoded: str) -> np.ndarray:
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise FrameError(f"image_base64 is not valid base64: {exc}") from exc
    if not raw:
        raise FrameError("image_base64 is empty")
    if len(raw) > request.app.state.settings.max_image_bytes:
        raise FrameError(
            f"image is too large ({len(raw)} bytes > "
            f"{request.app.state.settings.max_image_bytes} bytes)"
        )
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            rgb = np.asarray(image.convert("RGB"))
    except Exception as exc:
        raise FrameError(f"unreadable image: {exc}") from exc
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@router.get("/health")
def health(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    return {
        "status": "ok",
        "detector": settings.detector_id,
        "embedder": settings.embedder_id,
        "models_loaded": request.app.state.pipeline.is_loaded,
    }


@router.get("/v1/models")
def models(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    return models_payload(
        settings.model_dir,
        threshold=settings.cosine_threshold,
        short_side=settings.short_side,
        detector_id=settings.detector_id,
        embedder_id=settings.embedder_id,
    )


@router.post("/v1/infer")
def infer(request: Request, body: InferRequest) -> dict[str, Any]:
    bgr = _decode_frame(request, body.image_base64)
    result = request.app.state.pipeline.infer_frame(
        bgr,
        detector_id=body.detector_id,
        embedder_id=body.embedder_id,
        short_side=body.short_side,
    )
    ok, encoded_crop = cv2.imencode(".jpg", result.aligned_crop_bgr)
    if not ok:
        raise FrameError("could not encode aligned crop as JPEG")
    return {
        "model_id": result.model_id,
        "dim": result.dim,
        "preprocess_signature": result.preprocess_signature,
        "embedding": result.embedding.tolist(),
        "embedding_sha256": result.embedding_sha256,
        "aligned_crop_base64": base64.b64encode(encoded_crop.tobytes()).decode("ascii"),
        "detection": {
            "box": list(result.detection.box),
            "landmarks": result.detection.landmarks.tolist(),
            "score": result.detection.score,
        },
        "detector_id": result.detector_id,
        "latency_ms": result.latency_ms,
    }


@router.post("/v1/cache/lookup")
def cache_lookup(request: Request, body: CacheLookupRequest) -> dict[str, Any]:
    settings = request.app.state.settings
    vector = np.asarray(body.embedding, dtype=np.float32)
    hit = request.app.state.cache.lookup(
        vector,
        tenant_id=body.tenant_id,
        model_id=body.model_id,
        dim=body.dim,
        threshold=settings.cosine_threshold if body.threshold is None else body.threshold,
        gallery_version=body.gallery_version,
        signature=body.preprocess_signature or settings.preprocess_signature,
    )
    if hit is None:
        return {"hit": False}
    return {
        "hit": True,
        "identity_id": hit.identity_id,
        "student_id": hit.student_id,
        "name": hit.name,
        "similarity": hit.similarity,
        "threshold": hit.threshold,
        "gallery_version": hit.gallery_version,
        "source": "local-cache",
    }


@router.post("/v1/cache/clear")
def cache_clear(request: Request, body: CacheClearRequest) -> dict[str, Any]:
    cleared = request.app.state.cache.clear(tenant_id=body.tenant_id, model_id=body.model_id)
    return {"cleared": cleared}
