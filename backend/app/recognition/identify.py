"""Cosine top-1 identification against a tenant's in-memory gallery."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from app.config import Settings
from app.db.sqlite import Database


@dataclass(frozen=True)
class IdentificationResult:
    decision: str
    identity: dict[str, Any] | None
    similarity: float | None
    threshold: float
    gallery_version: int
    chance_level: str


class Identifier(Protocol):
    def identify(self, tenant_id: str, embedding: np.ndarray) -> IdentificationResult: ...


class GalleryIdentifier:
    """Loads the tenant gallery once per version/TTL and searches with ``matrix @ probe``."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self._cache: dict[str, tuple[int, float, np.ndarray, list[dict[str, Any]]]] = {}

    def identify(self, tenant_id: str, embedding: np.ndarray) -> IdentificationResult:
        matrix, records, version = self._gallery(tenant_id)
        probe = np.ascontiguousarray(embedding, dtype=np.float32)
        if probe.ndim != 1 or probe.shape[0] != self.settings.expected_dim:
            raise ValueError(f"bad probe shape: {probe.shape}")
        if matrix.shape[0] == 0:
            return IdentificationResult(
                decision="unknown", identity=None, similarity=None,
                threshold=self.settings.cosine_threshold, gallery_version=version,
                chance_level="n/a (empty gallery)",
            )
        if matrix.shape[1] != probe.shape[0]:
            raise ValueError(
                f"gallery dim {matrix.shape[1]} does not match probe dim {probe.shape[0]}"
            )
        scores = matrix @ probe
        index = int(np.argmax(scores))
        similarity = float(scores[index])
        known = similarity >= self.settings.cosine_threshold
        identity = records[index] if known else None
        return IdentificationResult(
            decision="known" if known else "unknown",
            identity=identity,
            similarity=similarity,
            threshold=self.settings.cosine_threshold,
            gallery_version=version,
            chance_level=self.settings.chance_level if records else "n/a (empty gallery)",
        )

    def invalidate(self, tenant_id: str | None = None) -> None:
        if tenant_id is None:
            self._cache.clear()
        else:
            self._cache.pop(tenant_id, None)

    def _gallery(self, tenant_id: str) -> tuple[np.ndarray, list[dict[str, Any]], int]:
        version = self.db.gallery_version(tenant_id)
        now = time.monotonic()
        cached = self._cache.get(tenant_id)
        if (
            cached is not None
            and cached[0] == version
            and now - cached[1] <= self.settings.gallery_version_ttl_seconds
        ):
            return cached[2], cached[3], cached[0]
        matrix, records = self.db.load_gallery(tenant_id, self.settings.expected_dim)
        self._cache[tenant_id] = (version, now, matrix, records)
        return matrix, records, version
