"""Unit tests for validation, gallery search and the read-only source bridge."""
from __future__ import annotations

import numpy as np
import pytest

from app import source_ref
from app.config import load_settings
from app.recognition.validate import EmbeddingChecks, ValidationError, embedding_sha256

SIGNATURE = "arcface_112_rgb_mean127.5_std127.5_v1"


def test_embedding_checks_accept_unit_vector():
    settings = load_settings({"JWT_SECRET": "x"})
    checker = EmbeddingChecks(settings)
    vector = np.zeros(512, dtype=np.float32)
    vector[3] = 1.0
    accepted = checker.validate("arcface_buffalo_l", 512, vector.tolist(), SIGNATURE)
    assert accepted.dtype == np.float32
    assert np.isclose(np.linalg.norm(accepted), 1.0)
    assert embedding_sha256(accepted) == embedding_sha256(accepted)

    with pytest.raises(ValidationError):
        checker.validate("other-model", 512, vector.tolist(), SIGNATURE)
    with pytest.raises(ValidationError):
        checker.validate("arcface_buffalo_l", 512, vector.tolist(), "bad-signature")
    with pytest.raises(ValidationError):
        checker.validate("arcface_buffalo_l", 512, [1.0] * 512, SIGNATURE)


def test_source_ref_rejects_non_allowlisted_paths():
    with pytest.raises(source_ref.SourceRefError):
        source_ref.read_text("weights/det_500m.onnx")
    with pytest.raises(source_ref.SourceRefError):
        source_ref.read_text("archive/SCface_database/../../weights/det_500m.onnx")


def test_gallery_search_uses_cosine_threshold(tmp_path):
    from app.db.sqlite import Database
    from app.recognition.identify import GalleryIdentifier

    settings = load_settings({"JWT_SECRET": "x", "DB_PATH": str(tmp_path / "g.sqlite3")})
    db = Database(settings.db_path)
    db.ensure_tenant("t", "T")
    probe = np.zeros(512, dtype=np.float32)
    probe[0] = 1.0
    db.insert_identity(
        tenant_id="t", identity_id="i1", student_id="S1", name="One", sha256="a" * 64,
        embedding_sha256=embedding_sha256(probe), model_id=settings.active_embedder,
        dim=512, preprocess_signature=SIGNATURE, embedding=probe,
    )
    identifier = GalleryIdentifier(db, settings)
    known = identifier.identify("t", probe)
    assert known.decision == "known" and known.similarity == pytest.approx(1.0)
    other = np.zeros(512, dtype=np.float32)
    other[1] = 1.0
    unknown = identifier.identify("t", other)
    assert unknown.decision == "unknown" and unknown.similarity == pytest.approx(0.0)
    db.close()
