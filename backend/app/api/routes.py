"""Central backend API. Images never appear in any request or response body."""
from __future__ import annotations

from typing import Any
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.auth.jwt import require_tenant
from app.config import Settings
from app.recognition.validate import embedding_sha256
from app.webhook.dispatcher import utc_now

router = APIRouter()


class EnrollRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    student_id: str = Field(min_length=1, max_length=200)
    model_id: str
    dim: int
    preprocess_signature: str
    sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    embedding: list[float]


class IdentifyRequest(BaseModel):
    model_id: str
    dim: int
    preprocess_signature: str
    embedding: list[float]
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{64}$")
    detector_id: str | None = None
    camera_id: str | None = None
    captured_at: str | None = None
    latency_ms: float | None = None


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _validate(request: Request, body: EnrollRequest | IdentifyRequest):
    return request.app.state.validator.validate(
        body.model_id, body.dim, body.embedding, body.preprocess_signature
    )


@router.get("/health")
def health(request: Request) -> dict[str, Any]:
    return {
        "status": "ok",
        "gallery_version": request.app.state.db.max_gallery_version(),
        "embedder": _settings(request).active_embedder,
    }


@router.get("/v1/models")
def models(request: Request, tenant_id: str = Depends(require_tenant)) -> dict[str, Any]:
    settings = _settings(request)
    return {
        "embedder": settings.active_embedder,
        "dim": settings.expected_dim,
        "preprocess_signature": settings.preprocess_signature,
        "threshold": settings.cosine_threshold,
        "chance_level": settings.chance_level,
        "accepts_images": False,
    }


@router.get("/v1/gallery/version")
def gallery_version(request: Request, tenant_id: str = Depends(require_tenant)) -> dict[str, Any]:
    return {"gallery_version": request.app.state.db.gallery_version(tenant_id)}


@router.post("/v1/enroll")
def enroll(
    request: Request,
    response: Response,
    body: EnrollRequest,
    tenant_id: str = Depends(require_tenant),
) -> dict[str, Any]:
    vector = _validate(request, body)
    settings = _settings(request)
    identity_id = uuid4().hex
    request.app.state.db.insert_identity(
        tenant_id=tenant_id,
        identity_id=identity_id,
        student_id=body.student_id,
        name=body.name,
        sha256=body.sha256.lower(),
        embedding_sha256=embedding_sha256(vector),
        model_id=settings.active_embedder,
        dim=settings.expected_dim,
        preprocess_signature=settings.preprocess_signature,
        embedding=vector,
    )
    version = request.app.state.db.bump_gallery_version(tenant_id)
    request.app.state.identifier.invalidate(tenant_id)
    response.headers["X-Gallery-Version"] = str(version)
    return {
        "identity_id": identity_id,
        "student_id": body.student_id,
        "gallery_version": version,
    }


@router.post("/v1/identify")
def identify(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    body: IdentifyRequest,
    tenant_id: str = Depends(require_tenant),
) -> dict[str, Any]:
    vector = _validate(request, body)
    settings = _settings(request)
    result = request.app.state.identifier.identify(tenant_id, vector)

    event_id = uuid4().hex
    db = request.app.state.db
    db.insert_event(
        event_id=event_id,
        tenant_id=tenant_id,
        identity_id=result.identity["id"] if result.identity else None,
        decision=result.decision,
        similarity=result.similarity,
        threshold=result.threshold,
        model_id=settings.active_embedder,
        detector_id=body.detector_id,
        sha256=body.sha256.lower() if body.sha256 else None,
        camera_id=body.camera_id,
        captured_at=body.captured_at,
        latency_ms=body.latency_ms,
    )
    event: dict[str, Any] = {
        "event_id": event_id,
        "tenant_id": tenant_id,
        "decision": result.decision,
        "identity": (
            {"student_id": result.identity["student_id"], "name": result.identity["name"]}
            if result.identity else None
        ),
        "similarity": result.similarity,
        "threshold": result.threshold,
        "model_id": settings.active_embedder,
        "camera_id": body.camera_id,
        "captured_at": body.captured_at,
        "timestamp": utc_now(),
    }
    delivery_id = request.app.state.webhook.enqueue(event)
    background_tasks.add_task(request.app.state.webhook.deliver, delivery_id, event)
    response.headers["X-Gallery-Version"] = str(result.gallery_version)
    return {
        "decision": result.decision,
        "identity_id": result.identity["id"] if result.identity else None,
        "student_id": result.identity["student_id"] if result.identity else None,
        "name": result.identity["name"] if result.identity else None,
        "similarity": result.similarity,
        "threshold": result.threshold,
        "gallery_version": result.gallery_version,
        "event_id": event_id,
        "webhook_queued": bool(delivery_id),
        "chance_level": result.chance_level,
    }


@router.get("/v1/events")
def events(
    request: Request,
    limit: int = 50,
    tenant_id: str = Depends(require_tenant),
) -> dict[str, Any]:
    return {"events": request.app.state.db.list_events(tenant_id, limit)}


@router.get("/v1/webhook/status")
def webhook_status(
    request: Request,
    event_id: str,
    tenant_id: str = Depends(require_tenant),
) -> dict[str, Any]:
    delivery = request.app.state.db.get_delivery(event_id, tenant_id)
    if delivery is None:
        raise HTTPException(status_code=404, detail="no webhook delivery for that event")
    return delivery
