"""FastAPI entry point: wiring only, no business logic."""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .api import auth, chat, documents, system
from .config import Settings, get_settings
from .container import Container, build_container
from .errors import AppError
from . import tracing
from .utils import configure_logging, logger, request_id_var

DESCRIPTION = """
Upload PDF/DOCX/TXT/MD files, ask questions in natural language and receive **cited** answers.
Use **Authorize** (top right) after `POST /api/auth/signup` + `POST /api/auth/login`
(the login form's *username* is your email).
"""


def _error(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": code, "message": message, "request_id": request_id_var.get()}},
        status_code=status, headers=headers,
    )


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    """Application factory (tests inject their own settings/container)."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        tracing.init_tracing(settings)
        app.state.container = container or build_container(settings)
        logger.info("Started with %s tracing=%s", settings.provider_label, tracing.is_enabled())
        yield
        tracing.flush()

    app = FastAPI(title=settings.app_name, description=DESCRIPTION, version="1.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """Assign a request id, log latency/errors (never bodies or secrets), record metrics."""
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id_var.set(rid)
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            ms = (time.perf_counter() - start) * 1000
            logger.info("%s %s -> %s in %.0fms", request.method, request.url.path, status, ms)
            c = getattr(request.app.state, "container", None)
            if c:
                c.metrics.record_request(ms, status)
            request_id_var.reset(token)

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError):
        return _error(exc.status_code, exc.code, exc.message, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return _error(422, "validation_error", f"Invalid request: {loc}: {first.get('msg', 'invalid')}")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException):
        return _error(exc.status_code, "http_error", str(exc.detail), getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        logger.exception("Unhandled error")
        return _error(500, "internal_error", "An unexpected error occurred.")

    for r in (system.router, auth.router, documents.router, chat.router):
        app.include_router(r)

    dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if dist.exists():  # single-service deployment: serve the built React app
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
