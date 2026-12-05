"""Client-side cache behaviour: hits, version invalidation, clear, signature change."""
from __future__ import annotations

import numpy as np

from app.cache.embedding_cache import EmbeddingCache

SIGNATURE = "arcface_112_rgb_mean127.5_std127.5_v1"


def probe(index: int = 0) -> np.ndarray:
    vector = np.zeros(512, dtype=np.float32)
    vector[index] = 1.0
    return vector


def test_cache_hit_miss_and_clear(settings):
    cache = EmbeddingCache(settings.cache_db)
    cache.upsert(
        probe(), tenant_id="t1", model_id="arcface_buffalo_l",
        identity_id="i1", student_id="S1", name="Aarav",
        similarity=0.95, threshold=0.42, gallery_version=7,
        signature=SIGNATURE,
    )
    hit = cache.lookup(
        probe(), tenant_id="t1", model_id="arcface_buffalo_l", dim=512,
        threshold=0.42, gallery_version=7, signature=SIGNATURE,
    )
    # Similarity is recomputed from the cached embedding against this probe (cosine = 1.0).
    assert hit is not None and hit.name == "Aarav" and hit.similarity == 1.0

    assert cache.lookup(
        probe(), tenant_id="t1", model_id="arcface_buffalo_l", dim=512,
        threshold=0.42, gallery_version=8, signature=SIGNATURE,
    ) is None
    assert cache.lookup(
        probe(1), tenant_id="t1", model_id="arcface_buffalo_l", dim=512,
        threshold=0.42, gallery_version=7, signature=SIGNATURE,
    ) is None

    assert cache.invalidate_older("t1", "arcface_buffalo_l", 8) == 1
    assert cache.clear("t1", "arcface_buffalo_l") == 0
    assert cache.row_count() == 0
    cache.close()


def test_signature_change_clears_cache(settings):
    cache = EmbeddingCache(settings.cache_db)
    cache.upsert(
        probe(), tenant_id="t1", model_id="arcface_buffalo_l",
        identity_id="i1", student_id="S1", name="Aarav",
        similarity=0.9, threshold=0.42, gallery_version=3, signature=SIGNATURE,
    )
    assert cache.row_count() == 1
    assert cache.lookup(
        probe(), tenant_id="t1", model_id="arcface_buffalo_l", dim=512,
        threshold=0.42, gallery_version=3, signature="changed-signature",
    ) is None
    assert cache.row_count() == 0
    cache.close()
