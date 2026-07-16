"""
Application factory.

`create_app()` is the single place that assembles the FastAPI
application: configuration, logging, middleware, routers, exception
handlers, and lifespan (startup/shutdown) hooks. Nothing else in the
codebase should construct a `FastAPI()` instance directly — this keeps
wiring centralized and makes the app trivial to instantiate
differently for tests (e.g. an in-memory DB) without duplicating setup.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.middleware.logging_middleware import RequestLoggingMiddleware
from backend.api.router import api_router
from backend.core.exception_handlers import register_exception_handlers
from backend.database.session import init_db
from config.logging_config import configure_logging
from config.settings import settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Runs once on startup and once on shutdown."""
    configure_logging()
    logger.info("Starting %s [%s]", settings.app_name, settings.environment)

    init_db()  # no-op until Phase 8 adds ORM models

    yield

    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Builds and returns a fully configured FastAPI application."""
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "AI-powered computer vision platform: real-time person "
            "detection, multi-object tracking, trajectory analytics, and "
            "reporting — for retail analytics, surveillance, sports "
            "analytics, and crowd/public-space monitoring."
        ),
        lifespan=lifespan,
    )

    _register_middleware(app)
    register_exception_handlers(app)
    app.include_router(api_router)

    return app


def _register_middleware(app: FastAPI) -> None:
    app.add_middleware(RequestLoggingMiddleware)

    # Permissive by default in development; tighten via settings once
    # the dashboard/frontend origin is finalized in later phases.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.environment == "development" else [],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
