"""SQLite gallery/events store.

Embeddings are stored as little-endian float32 BLOBs and loaded into contiguous NumPy
arrays once per gallery version; no SQLite query happens per recognition frame.
"""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

import numpy as np


class TenantNotFoundError(Exception):
    """The JWT tenant claim does not match a row in ``tenants``."""


class DuplicateIdentityError(Exception):
    """student_id, image sha256 or embedding sha256 already exists for this tenant."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    jwt_claim     TEXT NOT NULL,
    gallery_version INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS identities (
    id                 TEXT PRIMARY KEY,
    tenant_id          TEXT NOT NULL REFERENCES tenants(id),
    student_id         TEXT NOT NULL,
    name               TEXT NOT NULL,
    sha256             TEXT NOT NULL,
    embedding_sha256   TEXT NOT NULL,
    model_id           TEXT NOT NULL,
    dim                INTEGER NOT NULL,
    preprocess_signature TEXT NOT NULL,
    embedding          BLOB NOT NULL,
    enrolled_at        TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(tenant_id, student_id),
    UNIQUE(tenant_id, sha256),
    UNIQUE(tenant_id, embedding_sha256)
);

CREATE TABLE IF NOT EXISTS events (
    id            TEXT PRIMARY KEY,
    tenant_id     TEXT NOT NULL REFERENCES tenants(id),
    identity_id   TEXT,
    decision      TEXT NOT NULL,
    similarity    REAL,
    threshold     REAL,
    model_id      TEXT NOT NULL,
    detector_id   TEXT,
    sha256        TEXT,
    camera_id     TEXT,
    captured_at   TEXT,
    latency_ms    REAL,
    created_at    TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS webhook_deliveries (
    id            TEXT PRIMARY KEY,
    event_id      TEXT NOT NULL REFERENCES events(id),
    target_url    TEXT NOT NULL,
    status        TEXT NOT NULL,
    attempts      INTEGER NOT NULL DEFAULT 0,
    last_error    TEXT,
    created_at    TEXT DEFAULT CURRENT_TIMESTAMP,
    delivered_at  TEXT
);

CREATE INDEX IF NOT EXISTS idx_identities_tenant ON identities(tenant_id);
CREATE INDEX IF NOT EXISTS idx_events_tenant_time ON events(tenant_id, created_at);
"""


def vector_to_blob(vector: np.ndarray) -> bytes:
    """Canonical little-endian float32 representation (2048 bytes for 512-d)."""
    array = np.ascontiguousarray(vector, dtype="<f4")
    return array.tobytes()


def blob_to_vector(blob: bytes, dim: int) -> np.ndarray:
    array = np.frombuffer(blob, dtype="<f4")
    if array.shape[0] != dim:
        raise ValueError(f"stored embedding has dim {array.shape[0]}, expected {dim}")
    return np.ascontiguousarray(array, dtype=np.float32)


class Database:
    """Small synchronous SQLite wrapper, safe for FastAPI's thread pool."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=30000")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def ensure_tenant(self, tenant_id: str, name: str, jwt_claim: str | None = None) -> None:
        """Idempotent tenant seed for development/installation (not an API route)."""
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO tenants (id, name, jwt_claim) VALUES (?, ?, ?)",
                (tenant_id, name, jwt_claim or tenant_id),
            )
            self._conn.commit()

    def get_tenant(self, tenant_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tenants WHERE id = ?", (tenant_id,)).fetchone()
        if row is None:
            raise TenantNotFoundError(f"unknown tenant: {tenant_id}")
        return dict(row)

    def gallery_version(self, tenant_id: str) -> int:
        return int(self.get_tenant(tenant_id)["gallery_version"])

    def max_gallery_version(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(gallery_version), 0) AS v FROM tenants").fetchone()
        return int(row["v"])

    def bump_gallery_version(self, tenant_id: str) -> int:
        with self._lock:
            self._conn.execute(
                "UPDATE tenants SET gallery_version = gallery_version + 1 WHERE id = ?",
                (tenant_id,),
            )
            self._conn.commit()
        return self.gallery_version(tenant_id)

    def insert_identity(
        self,
        *,
        tenant_id: str,
        identity_id: str,
        student_id: str,
        name: str,
        sha256: str,
        embedding_sha256: str,
        model_id: str,
        dim: int,
        preprocess_signature: str,
        embedding: np.ndarray,
    ) -> None:
        try:
            with self._lock:
                self._conn.execute(
                    """INSERT INTO identities
                       (id, tenant_id, student_id, name, sha256, embedding_sha256,
                        model_id, dim, preprocess_signature, embedding)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        identity_id, tenant_id, student_id, name, sha256, embedding_sha256,
                        model_id, dim, preprocess_signature, vector_to_blob(embedding),
                    ),
                )
                self._conn.commit()
        except sqlite3.IntegrityError as exc:
            raise DuplicateIdentityError(str(exc)) from exc

    def load_gallery(self, tenant_id: str, dim: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Return a contiguous (N, D) matrix and its identity rows (fixed order)."""
        with self._lock:
            rows = self._conn.execute(
                """SELECT id, student_id, name, embedding FROM identities
                   WHERE tenant_id = ? AND dim = ? ORDER BY id""",
                (tenant_id, dim),
            ).fetchall()
        if not rows:
            empty = np.empty((0, dim), dtype=np.float32)
            return empty, []
        vectors = [blob_to_vector(row["embedding"], dim) for row in rows]
        matrix = np.ascontiguousarray(np.stack(vectors, axis=0), dtype=np.float32)
        records = [
            {"id": row["id"], "student_id": row["student_id"], "name": row["name"]}
            for row in rows
        ]
        return matrix, records

    def insert_event(
        self,
        *,
        event_id: str,
        tenant_id: str,
        identity_id: str | None,
        decision: str,
        similarity: float | None,
        threshold: float,
        model_id: str,
        detector_id: str | None,
        sha256: str | None,
        camera_id: str | None,
        captured_at: str | None,
        latency_ms: float | None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO events
                   (id, tenant_id, identity_id, decision, similarity, threshold, model_id,
                    detector_id, sha256, camera_id, captured_at, latency_ms)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event_id, tenant_id, identity_id, decision, similarity, threshold,
                    model_id, detector_id, sha256, camera_id, captured_at, latency_ms,
                ),
            )
            self._conn.commit()

    def insert_delivery(self, delivery_id: str, event_id: str, target_url: str) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO webhook_deliveries (id, event_id, target_url, status)
                   VALUES (?, ?, ?, 'pending')""",
                (delivery_id, event_id, target_url),
            )
            self._conn.commit()

    def update_delivery(
        self,
        delivery_id: str,
        *,
        status: str,
        attempts: int,
        last_error: str | None = None,
        delivered_at: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """UPDATE webhook_deliveries
                   SET status = ?, attempts = ?, last_error = ?, delivered_at = ?
                   WHERE id = ?""",
                (status, attempts, last_error, delivered_at, delivery_id),
            )
            self._conn.commit()

    def get_delivery(self, event_id: str, tenant_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """SELECT d.* FROM webhook_deliveries d
                   JOIN events e ON e.id = d.event_id
                   WHERE d.event_id = ? AND e.tenant_id = ?
                   ORDER BY d.created_at DESC LIMIT 1""",
                (event_id, tenant_id),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_events(self, tenant_id: str, limit: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT * FROM events WHERE tenant_id = ?
                   ORDER BY created_at DESC, id DESC LIMIT ?""",
                (tenant_id, max(1, min(int(limit), 500))),
            ).fetchall()
        return [dict(row) for row in rows]

    def identities_without_embeddings(self, tenant_id: str) -> Iterable[dict[str, Any]]:
        """Used by offline evals only; never on a recognition request path."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, student_id, name, model_id FROM identities WHERE tenant_id = ? ORDER BY id",
                (tenant_id,),
            ).fetchall()
        return [dict(row) for row in rows]
