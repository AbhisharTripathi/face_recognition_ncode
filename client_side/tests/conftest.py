"""Shared fixtures: fake vision adapters keep tests independent of ONNX weights."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.cache.embedding_cache import EmbeddingCache  # noqa: E402
from app.config import load_client_settings  # noqa: E402
from app.pipeline import Pipeline  # noqa: E402
from app.vision.align import ARCFACE_5PT  # noqa: E402
from app.vision.detector import Detection  # noqa: E402


@pytest.fixture
def settings(tmp_path):
    return load_client_settings(
        {
            "CLIENT_CACHE_DB": str(tmp_path / "cache.sqlite3"),
            "CLIENT_MODEL_DIR": str(tmp_path / "models"),
        }
    )


class FakeDetector:
    name = "scrfd_500m"

    def __init__(self, detections=None) -> None:
        self.detections = detections

    def detect(self, bgr: np.ndarray, short_side: int = 320) -> list[Detection]:
        if self.detections is not None:
            return self.detections
        return [
            Detection(
                box=(0.0, 0.0, 111.0, 111.0),
                landmarks=ARCFACE_5PT.copy(),
                score=0.98,
            )
        ]


class FakeEmbedder:
    name = "arcface_buffalo_l"
    input_size = 112
    dim = 512
    colour_order = "RGB"

    def embed(self, aligned_rgb: np.ndarray) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        vector[0] = 1.0
        return vector


def make_pipeline(settings, detector=None, embedder=None) -> Pipeline:
    return Pipeline(
        settings,
        detector=detector or FakeDetector(),
        embedder=embedder or FakeEmbedder(),
    )
