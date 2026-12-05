"""Embedding / model / signature validation on the central backend."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from app.config import Settings


class ValidationError(Exception):
    """Bad embedding payload (mapped to HTTP 422)."""


class EmbeddingValidator(Protocol):
    def validate(
        self, model_id: str, dim: int, vector: list[float], signature: str
    ) -> np.ndarray: ...


class EmbeddingChecks:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def validate(
        self, model_id: str, dim: int, vector: list[float], signature: str
    ) -> np.ndarray:
        if model_id != self.settings.active_embedder:
            raise ValidationError(
                f"model_id {model_id!r} does not match active embedder "
                f"{self.settings.active_embedder!r}"
            )
        if dim != self.settings.expected_dim:
            raise ValidationError(
                f"dim {dim} does not match expected dim {self.settings.expected_dim}"
            )
        if signature != self.settings.preprocess_signature:
            raise ValidationError(
                f"preprocess_signature {signature!r} does not match "
                f"{self.settings.preprocess_signature!r}"
            )
        array = np.asarray(vector, dtype=np.float64)
        if array.ndim != 1 or array.shape[0] != dim:
            raise ValidationError(f"embedding must be a flat vector of {dim} floats")
        if not np.all(np.isfinite(array)):
            raise ValidationError("embedding contains non-finite values")
        norm = float(np.linalg.norm(array))
        if abs(norm - 1.0) > self.settings.norm_tolerance:
            raise ValidationError(f"embedding is not L2-normalized (norm={norm:.6f})")
        # Do not re-normalize: the client is authoritative for its unit vector.
        return np.ascontiguousarray(array, dtype=np.float32)


def embedding_sha256(vector: np.ndarray) -> str:
    """SHA-256 over canonical little-endian float32 bytes."""
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(vector, dtype="<f4").tobytes()).hexdigest()
