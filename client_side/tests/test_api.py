"""Loopback HTTP surface tests, using injected fake vision adapters."""
from __future__ import annotations

import base64

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.cache.embedding_cache import EmbeddingCache
from app.main import create_app

from conftest import make_pipeline


def test_infer_and_cache_routes(settings):
    pipeline = make_pipeline(settings)
    cache = EmbeddingCache(settings.cache_db)
    app = create_app(settings, pipeline=pipeline, cache=cache)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["detector"] == "scrfd_500m"

        models = client.get("/v1/models").json()
        assert models["dim"] == 512
        assert models["preprocess_signature"] == settings.preprocess_signature
        assert models["short_side"] == 320

        ok, jpeg = cv2.imencode(".jpg", np.zeros((112, 112, 3), dtype=np.uint8))
        assert ok
        response = client.post(
            "/v1/infer", json={"image_base64": base64.b64encode(jpeg.tobytes()).decode("ascii")}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["dim"] == 512 and len(body["embedding"]) == 512
        assert (body["detection"]["score"]) == 0.98
        crop = np.frombuffer(base64.b64decode(body["aligned_crop_base64"]), dtype=np.uint8)
        assert cv2.imdecode(crop, cv2.IMREAD_COLOR).shape == (112, 112, 3)

        cleared = client.post("/v1/cache/clear", json={})
        assert cleared.status_code == 200 and cleared.json()["cleared"] == 0

        bad = client.post("/v1/infer", json={"image_base64": "not-base64!"})
        assert bad.status_code == 422


def test_client_cors_allowlist(settings):
    app = create_app(settings, pipeline=make_pipeline(settings), cache=EmbeddingCache(settings.cache_db))
    with TestClient(app) as client:
        preflight = client.options(
            "/v1/infer",
            headers={
                "Origin": "http://127.0.0.1:8765",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:8765"
        blocked = client.options(
            "/v1/infer", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"}
        )
        assert "Access-Control-Allow-Origin" not in blocked.headers
