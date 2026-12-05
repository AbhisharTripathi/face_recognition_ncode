"""JWT authentication. The tenant_id claim is the only source of tenancy."""
from __future__ import annotations

from typing import Any

import jwt
from fastapi import Request

from app.config import Settings
from app.db.sqlite import Database, TenantNotFoundError


class AuthError(Exception):
    def __init__(self, message: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.status_code = status_code


class AuthConfigError(Exception):
    """Raised at startup if neither JWT_SECRET nor JWKS_URL is configured."""


class JWTAuth:
    HS_ALGORITHMS = ["HS256"]
    ASYMMETRIC_ALGORITHMS = ["RS256", "ES256", "RS384", "ES384"]

    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db
        self._jwks_client: Any | None = None
        if not settings.jwt_secret and not settings.jwks_url:
            raise AuthConfigError("configure JWT_SECRET or JWKS_URL before starting the backend")

    def decode(self, token: str) -> str:
        kwargs: dict[str, Any] = {}
        if self.settings.jwt_secret:
            algorithms = self.HS_ALGORITHMS
            key: Any = self.settings.jwt_secret
        else:
            algorithms = self.ASYMMETRIC_ALGORITHMS
            import jwt as pyjwt  # PyJWKClient is optional at runtime

            if self._jwks_client is None:
                self._jwks_client = pyjwt.PyJWKClient(str(self.settings.jwks_url))
            try:
                key = self._jwks_client.get_signing_key_from_jwt(token).key
            except Exception as exc:  # network/key errors -> clear auth failure
                raise AuthError(f"could not resolve JWKS signing key: {exc}") from exc
        if self.settings.jwt_audience:
            kwargs["audience"] = self.settings.jwt_audience
        if self.settings.jwt_issuer:
            kwargs["issuer"] = self.settings.jwt_issuer
        try:
            payload = jwt.decode(token, key, algorithms=algorithms, **kwargs)
        except jwt.PyJWTError as exc:
            raise AuthError(f"invalid JWT: {exc}") from exc

        tenant_id = payload.get(self.settings.jwt_tenant_claim)
        if not isinstance(tenant_id, str) or not tenant_id:
            raise AuthError(f"JWT is missing the '{self.settings.jwt_tenant_claim}' claim")
        try:
            self.db.get_tenant(tenant_id)
        except TenantNotFoundError as exc:
            raise AuthError(str(exc), status_code=403) from exc
        return tenant_id


def require_tenant(request: Request) -> str:
    """FastAPI dependency: parse ``Authorization: Bearer <JWT>`` and return tenant id."""
    header = request.headers.get("authorization", "")
    parts = header.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise AuthError("missing or malformed Authorization header")
    return request.app.state.auth.decode(parts[1])
