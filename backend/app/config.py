"""Central backend configuration (all values overridable via environment)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_EMBEDDER = "arcface_buffalo_l"
DEFAULT_SIGNATURE = "arcface_112_rgb_mean127.5_std127.5_v1"


@dataclass
class Settings:
    # Auth: exactly one of jwt_secret / jwks_url is required at startup.
    jwt_secret: str | None = None
    jwks_url: str | None = None
    jwt_audience: str | None = None
    jwt_issuer: str | None = None
    jwt_tenant_claim: str = "tenant_id"

    db_path: Path = REPO_ROOT / "backend" / "data" / "gallery.sqlite3"
    cors_allow_origins: str = ""

    active_embedder: str = DEFAULT_EMBEDDER
    expected_dim: int = 512
    preprocess_signature: str = DEFAULT_SIGNATURE
    cosine_threshold: float = 0.60
    norm_tolerance: float = 1e-2
    chance_level: str = "1/130"

    webhook_url: str = ""
    webhook_secret: str = ""
    webhook_timeout_ms: int = 3000
    webhook_max_retries: int = 3
    webhook_backoff_base_seconds: float = 1.0

    gallery_version_ttl_seconds: int = 30


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    return default if raw is None or raw == "" else int(raw)


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    return default if raw is None or raw == "" else float(raw)


def _optional(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name)
    return value if value else None


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build settings from a mapping (defaults to ``os.environ``)."""
    source: Mapping[str, str] = os.environ if env is None else env
    return Settings(
        jwt_secret=_optional(source, "JWT_SECRET"),
        jwks_url=_optional(source, "JWKS_URL"),
        jwt_audience=_optional(source, "JWT_AUDIENCE"),
        jwt_issuer=_optional(source, "JWT_ISSUER"),
        jwt_tenant_claim=source.get("JWT_TENANT_CLAIM", "tenant_id"),
        db_path=Path(source.get("DB_PATH") or str(REPO_ROOT / "backend" / "data" / "gallery.sqlite3")),
        cors_allow_origins=source.get("CORS_ALLOW_ORIGINS", ""),
        active_embedder=source.get("ACTIVE_EMBEDDER", DEFAULT_EMBEDDER),
        expected_dim=_int(source, "EXPECTED_DIM", 512),
        preprocess_signature=source.get("PREPROCESS_SIGNATURE", DEFAULT_SIGNATURE),
        cosine_threshold=_float(source, "COSINE_THRESHOLD", 0.60),
        norm_tolerance=_float(source, "EMBEDDING_NORM_TOLERANCE", 1e-2),
        chance_level=source.get("CHANCE_LEVEL", "1/130"),
        webhook_url=source.get("WEBHOOK_URL", ""),
        webhook_secret=source.get("WEBHOOK_SECRET", ""),
        webhook_timeout_ms=_int(source, "WEBHOOK_TIMEOUT_MS", 3000),
        webhook_max_retries=_int(source, "WEBHOOK_MAX_RETRIES", 3),
        webhook_backoff_base_seconds=_float(source, "WEBHOOK_BACKOFF_BASE_SECONDS", 1.0),
        gallery_version_ttl_seconds=_int(source, "GALLERY_VERSION_TTL_SECONDS", 30),
    )
