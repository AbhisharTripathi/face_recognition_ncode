"""Client-side FastAPI app factory. Uvicorn must bind to 127.0.0.1 only."""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.cache.embedding_cache import EmbeddingCache
from app.config import ClientSettings, load_client_settings
from app.pipeline import Pipeline, PipelineError
from app.vision.detector import ModelFileMissingError, UnsupportedModelError
from app.vision.embedder import EmbedderError
from app.vision.registry import UnknownModelError

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def create_app(
    settings: ClientSettings | None = None,
    *,
    pipeline: Pipeline | None = None,
    cache: EmbeddingCache | None = None,
) -> FastAPI:
    settings = settings or load_client_settings()

    if settings.inference_host not in LOOPBACK_HOSTS:
        raise RuntimeError(
            f"client inference host must be loopback, got {settings.inference_host!r}"
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.cache = cache or EmbeddingCache(settings.cache_db)
        app.state.pipeline = pipeline or Pipeline(settings)
        try:
            yield
        finally:
            app.state.pipeline.close()
            app.state.cache.close()

    app = FastAPI(title="Sutram face recognition (client inference)", lifespan=lifespan)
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

    @app.exception_handler(PipelineError)
    async def _pipeline_error(request: Request, exc: PipelineError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.exception_handler(ModelFileMissingError)
    async def _missing_model(request: Request, exc: ModelFileMissingError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(UnsupportedModelError)
    @app.exception_handler(UnknownModelError)
    @app.exception_handler(EmbedderError)
    async def _model_error(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    return app


app = create_app()
