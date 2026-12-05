"""Local SQLite cache of identified embeddings (optimisation only, never authoritative)."""
from __future__ import annotations

import hashlib
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS cache_v1 (
    tenant_id       TEXT NOT NULL,
    model_id        TEXT NOT NULL,
    embedding_hash  TEXT NOT NULL,
    embedding       BLOB NOT NULL,
    identity_id     TEXT NOT NULL,
    student_id      TEXT NOT NULL,
    name            TEXT NOT NULL,
    similarity      REAL NOT NULL,
    threshold       REAL NOT NULL,
    gallery_version INTEGER NOT NULL,
    created_at      TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (tenant_id, model_id, embedding_hash)
);
CREATE TABLE IF NOT EXISTS cache_meta (
    model_id             TEXT PRIMARY KEY,
    dim                  INTEGER NOT NULL,
    preprocess_signature TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cache_tenant_model ON cache_v1(tenant_id, model_id);
"""


@dataclass(frozen=True)
class CacheHit:
    identity_id: str
    student_id: str
    name: str
    similarity: float
    threshold: float
    gallery_version: int
    embedding_hash: str


def embedding_hash(vector: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(vector, dtype="<f4").tobytes()).hexdigest()


class EmbeddingCache:
    """Cosine lookup over a contiguous (N, D) matrix loaded per tenant/model."""

    def __init__(self, db_path: Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=30000")
            self._conn.executescript(SCHEMA)
            self._conn.commit()
        self._matrix_cache: dict[tuple[str, str], tuple[np.ndarray, list[sqlite3.Row]]] = {}

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _invalidate(self, tenant_id: str | None = None, model_id: str | None = None) -> None:
        if tenant_id is None and model_id is None:
            self._matrix_cache.clear()
            return
        for key in list(self._matrix_cache):
            if (tenant_id is None or key[0] == tenant_id) and (model_id is None or key[1] == model_id):
                self._matrix_cache.pop(key, None)

    def _check_meta(self, model_id: str, dim: int, signature: str) -> None:
        """A model/dim/signature change clears the cache (fail loudly, no stale hits)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT dim, preprocess_signature FROM cache_meta WHERE model_id = ?", (model_id,)
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO cache_meta (model_id, dim, preprocess_signature) VALUES (?, ?, ?)",
                    (model_id, dim, signature),
                )
                self._conn.commit()
                return
            if int(row["dim"]) != dim or row["preprocess_signature"] != signature:
                self._conn.execute("DELETE FROM cache_v1 WHERE model_id = ?", (model_id,))
                self._conn.execute(
                    "UPDATE cache_meta SET dim = ?, preprocess_signature = ? WHERE model_id = ?",
                    (dim, signature, model_id),
                )
                self._conn.commit()
                self._invalidate(model_id=model_id)

    def lookup(
        self,
        probe: np.ndarray,
        *,
        tenant_id: str,
        model_id: str,
        dim: int,
        threshold: float,
        gallery_version: int,
        signature: str,
    ) -> CacheHit | None:
        self._check_meta(model_id, dim, signature)
        vector = np.ascontiguousarray(probe, dtype=np.float32)
        if vector.shape != (dim,):
            raise ValueError(f"probe must have shape ({dim},), got {vector.shape}")
        key = (tenant_id, model_id)
        with self._lock:
            cached = self._matrix_cache.get(key)
            if cached is None:
                rows = self._conn.execute(
                    "SELECT * FROM cache_v1 WHERE tenant_id = ? AND model_id = ? ORDER BY embedding_hash",
                    key,
                ).fetchall()
                if not rows:
                    return None
                matrix = np.ascontiguousarray(
                    np.stack([np.frombuffer(row["embedding"], dtype="<f4") for row in rows]),
                    dtype=np.float32,
                )
                cached = (matrix, list(rows))
                self._matrix_cache[key] = cached
            matrix, rows = cached
            if matrix.shape[1] != dim:
                self._invalidate(tenant_id, model_id)
                return None
            scores = matrix @ vector
            index = int(np.argmax(scores))
            similarity = float(scores[index])
            row = rows[index]
            if similarity < threshold or int(row["gallery_version"]) != int(gallery_version):
                return None
            return CacheHit(
                identity_id=str(row["identity_id"]),
                student_id=str(row["student_id"]),
                name=str(row["name"]),
                similarity=similarity,
                threshold=float(row["threshold"]),
                gallery_version=int(row["gallery_version"]),
                embedding_hash=str(row["embedding_hash"]),
            )

    def upsert(
        self,
        probe: np.ndarray,
        *,
        tenant_id: str,
        model_id: str,
        identity_id: str,
        student_id: str,
        name: str,
        similarity: float,
        threshold: float,
        gallery_version: int,
        dim: int | None = None,
        signature: str | None = None,
    ) -> str:
        vector = np.ascontiguousarray(probe, dtype=np.float32)
        if dim is None:
            dim = int(vector.shape[0])
        if signature is not None:
            self._check_meta(model_id, dim, signature)
        digest = embedding_hash(vector)
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO cache_v1
                   (tenant_id, model_id, embedding_hash, embedding, identity_id,
                    student_id, name, similarity, threshold, gallery_version)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    tenant_id, model_id, digest, vector.astype("<f4").tobytes(),
                    identity_id, student_id, name, float(similarity), float(threshold),
                    int(gallery_version),
                ),
            )
            self._conn.commit()
        self._invalidate(tenant_id, model_id)
        return digest

    def invalidate_older(self, tenant_id: str, model_id: str, gallery_version: int) -> int:
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM cache_v1 WHERE tenant_id = ? AND model_id = ? AND gallery_version < ?",
                (tenant_id, model_id, int(gallery_version)),
            )
            self._conn.commit()
            deleted = cursor.rowcount
        self._invalidate(tenant_id, model_id)
        return int(deleted)

    def clear(self, tenant_id: str | None = None, model_id: str | None = None) -> int:
        clauses: list[str] = []
        values: list[Any] = []
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            values.append(tenant_id)
        if model_id is not None:
            clauses.append("model_id = ?")
            values.append(model_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            cursor = self._conn.execute(f"DELETE FROM cache_v1{where}", values)
            self._conn.commit()
            deleted = cursor.rowcount
        self._invalidate(tenant_id, model_id)
        return int(deleted)

    def row_count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) AS n FROM cache_v1").fetchone()["n"])
