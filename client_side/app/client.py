"""httpx client for the central backend (embeddings only, JWT header only)."""
from __future__ import annotations

from typing import Any

import httpx

from app.config import ClientSettings


class CentralClientError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class CentralClient:
    def __init__(self, settings: ClientSettings | None = None, client: httpx.Client | None = None) -> None:
        self.settings = settings or ClientSettings()
        self._client = client or httpx.Client(base_url=self.settings.central_api_url, timeout=15.0)
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _auth_headers(self) -> dict[str, str]:
        if not self.settings.client_jwt:
            raise CentralClientError("CLIENT_JWT is not configured; set it to a valid token")
        return {"Authorization": f"Bearer {self.settings.client_jwt}"}

    @staticmethod
    def _error(response: httpx.Response) -> CentralClientError:
        return CentralClientError(
            f"central backend returned {response.status_code}: {response.text[:500]}",
            response.status_code,
        )

    def health(self) -> dict[str, Any]:
        response = self._client.get("/health")
        if response.status_code != 200:
            raise self._error(response)
        return response.json()

    def gallery_version(self) -> int:
        response = self._client.get("/v1/gallery/version", headers=self._auth_headers())
        if response.status_code != 200:
            raise self._error(response)
        return int(response.json()["gallery_version"])

    def enroll(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._client.post("/v1/enroll", json=payload, headers=self._auth_headers())
        if response.status_code != 200:
            raise self._error(response)
        return response.json()

    def identify(self, payload: dict[str, Any]) -> tuple[dict[str, Any], int | None]:
        response = self._client.post("/v1/identify", json=payload, headers=self._auth_headers())
        if response.status_code != 200:
            raise self._error(response)
        raw_version = response.headers.get("X-Gallery-Version")
        return response.json(), int(raw_version) if raw_version else None
