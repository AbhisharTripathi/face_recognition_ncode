"""Alignment and pipeline unit tests."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.pipeline import NoFaceError
from app.vision.align import ARCFACE_5PT, align_face, estimate_similarity
from app.vision.detector import Detection
from app.vision.registry import get_embedder_spec

from conftest import FakeDetector, make_pipeline


def test_alignment_maps_landmarks_to_template():
    image = np.zeros((112, 112, 3), dtype=np.uint8)
    x, y = np.rint(ARCFACE_5PT[0]).astype(int)
    image[y, x] = 255
    aligned = align_face(image, ARCFACE_5PT.copy(), size=112)
    _, _, _, max_location = cv2.minMaxLoc(aligned[:, :, 0])
    assert np.linalg.norm(np.array(max_location) - ARCFACE_5PT[0]) < 2.0

    with pytest.raises(ValueError):
        align_face(image, np.zeros((5, 2)), size=112)  # degenerate landmarks
    assert estimate_similarity(ARCFACE_5PT, ARCFACE_5PT).shape == (2, 3)


def test_pipeline_returns_embedding_crop_and_hash(settings):
    pipeline = make_pipeline(settings)
    result = pipeline.infer_frame(np.zeros((112, 112, 3), dtype=np.uint8))
    assert result.model_id == "arcface_buffalo_l"
    assert result.dim == 512
    assert result.embedding.shape == (512,)
    assert np.isclose(np.linalg.norm(result.embedding), 1.0)
    assert len(result.embedding_sha256) == 64
    assert result.aligned_crop_bgr.shape == (112, 112, 3)
    assert result.detection.score == pytest.approx(0.98)
    assert result.latency_ms >= 0
    assert result.preprocess_signature == get_embedder_spec(result.model_id).preprocess_signature
    assert result.preprocess_signature == settings.preprocess_signature
    pipeline.close()


def test_pipeline_fails_loudly_on_no_face(settings):
    detector = FakeDetector(detections=[])
    pipeline = make_pipeline(settings, detector=detector)
    with pytest.raises(NoFaceError):
        pipeline.infer_frame(np.zeros((112, 112, 3), dtype=np.uint8))
    pipeline.close()
