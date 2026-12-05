"""Shared fixtures for the central backend tests."""
from __future__ import annotations

import sys
from pathlib import Path

import jwt
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import load_settings  # noqa: E402
from app.main import create_app  # noqa: E402

SECRET = "test-secret-with-at-least-32-bytes-length"
SIGNATURE = "arcface_112_rgb_mean127.5_std127.5_v1"


@pytest.fixture
def harness(tmp_path):
    settings = load_settings(
        {
            "JWT_SECRET": SECRET,
            "DB_PATH": str(tmp_path / "gallery.sqlite3"),
            "CORS_ALLOW_ORIGINS": "http://127.0.0.1:8765",
        }
    )
    app = create_app(settings)
    with TestClient(app) as client:
        app.state.db.ensure_tenant("tenant-a", "Tenant A")
        app.state.db.ensure_tenant("tenant-b", "Tenant B")
        yield client, app, settings


def auth(tenant: str = "tenant-a") -> dict[str, str]:
    token = jwt.encode({"tenant_id": tenant, "sub": "test-kiosk"}, SECRET, algorithm="HS256")
    return {"Authorization": f"Bearer {token}"}


def one_hot(index: int = 0) -> list[float]:
    vector = np.zeros(512, dtype=np.float32)
    vector[index] = 1.0
    return vector.tolist()


def enroll_body(**overrides) -> dict:
    body = {
        "name": "Aarav Sharma",
        "student_id": "SUTRAM-001",
        "model_id": "arcface_buffalo_l",
        "dim": 512,
        "preprocess_signature": SIGNATURE,
        "sha256": "a" * 64,
        "embedding": one_hot(0),
    }
    body.update(overrides)
    return body


def identify_body(**overrides) -> dict:
    body = {
        "model_id": "arcface_buffalo_l",
        "dim": 512,
        "preprocess_signature": SIGNATURE,
        "embedding": one_hot(0),
        "detector_id": "scrfd_500m",
        "camera_id": "cam-entrance-1",
        "captured_at": "2026-11-25T09:12:33Z",
        "latency_ms": 212.4,
    }
    body.update(overrides)
    return body
