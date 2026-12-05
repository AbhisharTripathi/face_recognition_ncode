"""Client-side configuration. Inference binds to loopback only."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SIGNATURE = "arcface_112_rgb_mean127.5_std127.5_v1"


@dataclass
class ClientSettings:
    inference_host: str = "127.0.0.1"
    inference_port: int = 8765
    model_dir: Path = REPO_ROOT / "client_side" / "models"
    cache_db: Path = REPO_ROOT / "client_side" / "data" / "cache.sqlite3"
    short_side: int = 320
    cors_allow_origins: str = "http://127.0.0.1:8765"
    central_api_url: str = "http://localhost:8000"
    client_jwt: str = ""
    client_tenant_id: str = "sutram-main"  # local cache key only; backend uses the JWT claim
    detector_id: str = "scrfd_500m"
    embedder_id: str = "arcface_buffalo_l"
    expected_dim: int = 512
    preprocess_signature: str = DEFAULT_SIGNATURE
    cosine_threshold: float = 0.42
    onnx_threads: int = 4
    max_image_bytes: int = 8 * 1024 * 1024


def load_client_settings(env: Mapping[str, str] | None = None) -> ClientSettings:
    source: Mapping[str, str] = os.environ if env is None else env

    def integer(name: str, default: int) -> int:
        raw = source.get(name)
        return default if raw is None or raw == "" else int(raw)

    def number(name: str, default: float) -> float:
        raw = source.get(name)
        return default if raw is None or raw == "" else float(raw)

    return ClientSettings(
        inference_host=source.get("CLIENT_INFERENCE_HOST", "127.0.0.1"),
        inference_port=integer("CLIENT_INFERENCE_PORT", 8765),
        model_dir=Path(
            source.get("CLIENT_MODEL_DIR") or str(REPO_ROOT / "client_side" / "models")
        ),
        cache_db=Path(
            source.get("CLIENT_CACHE_DB")
            or str(REPO_ROOT / "client_side" / "data" / "cache.sqlite3")
        ),
        short_side=integer("CLIENT_SHORT_SIDE", 320),
        cors_allow_origins=source.get("CLIENT_CORS_ALLOW_ORIGINS", "http://127.0.0.1:8765"),
        central_api_url=source.get("CENTRAL_API_URL", "http://localhost:8000"),
        client_jwt=source.get("CLIENT_JWT", ""),
        client_tenant_id=source.get("CLIENT_TENANT_ID", "sutram-main"),
        detector_id=source.get("CLIENT_DETECTOR_ID", "scrfd_500m"),
        embedder_id=source.get("CLIENT_EMBEDDER_ID", "arcface_buffalo_l"),
        expected_dim=integer("EXPECTED_DIM", 512),
        preprocess_signature=source.get("PREPROCESS_SIGNATURE", DEFAULT_SIGNATURE),
        cosine_threshold=number("COSINE_THRESHOLD", 0.42),
        onnx_threads=integer("ONNX_NUM_THREADS", 4),
    )
