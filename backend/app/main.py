"""Central FastAPI application factory."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.auth.jwt import AuthError, AuthConfigError, JWTAuth, require_tenant  # noqa: F401
from app.config import Settings, load_settings
from app.db.sqlite import Database, DuplicateIdentityError, TenantNotFoundError
from app.recognition.identify import GalleryIdentifier
from app.recognition.validate import EmbeddingChecks, ValidationError
from app.webhook.dispatcher import HttpWebhookDispatcher

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db = Database(settings.db_path)
        auth = JWTAuth(settings, db)
        app.state.settings = settings
        app.state.db = db
        app.state.auth = auth
        app.state.validator = EmbeddingChecks(settings)
        app.state.identifier = GalleryIdentifier(db, settings)
        app.state.webhook = HttpWebhookDispatcher(db, settings)
        if not settings.webhook_url:
            logger.warning("WEBHOOK_URL is empty; webhook deliveries are logged only")
        try:
            yield
        finally:
            db.close()

    app = FastAPI(title="Sutram face recognition (central)", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_allow_origins.split(",") if o.strip()],
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Camera-Id", "X-Capture-Ts"],
        expose_headers=["X-Gallery-Version"],
        max_age=600,
    )
    app.include_router(router)

    @app.exception_handler(AuthError)
    async def _auth_error(request: Request, exc: AuthError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.exception_handler(ValidationError)
    async def _validation_error(request: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(DuplicateIdentityError)
    async def _duplicate_error(request: Request, exc: DuplicateIdentityError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(TenantNotFoundError)
    async def _tenant_error(request: Request, exc: TenantNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    @app.exception_handler(AuthConfigError)
    async def _config_error(request: Request, exc: AuthConfigError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    return app


app = create_app()
