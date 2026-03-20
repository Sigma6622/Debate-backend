"""
main.py — FastAPI Backend for Multi-LLM Debate API
----------------------------------------------------
Run locally:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

Deploy to Railway:
    Push this folder to GitHub → connect repo in Railway dashboard.
    Set all environment variables in Railway's Variables panel.

Required environment variables (.env):
    GEMINI_API_KEY      — Google Gemini
    GROQ_API_KEY        — Groq (LLaMA 3.3)
    MISTRAL_API_KEY     — Mistral
    APP_API_KEY         — Secret key clients must send as X-API-Key header
    ALLOWED_ORIGINS     — Comma-separated list of allowed frontend origins
                          e.g. https://my-debate-app.vercel.app
                          Leave unset or "*" for development only.
"""

import os
import uuid
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from llm_adapter import check_environment, run_debate, validate_query

load_dotenv()

# ─── LOGGING ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","name":"%(name)s","msg":"%(message)s"}',
)
logger = logging.getLogger(__name__)


# ─── STARTUP / SHUTDOWN LIFECYCLE ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Validate environment at startup; log a clean shutdown."""
    warnings = check_environment()
    for w in warnings:
        logger.warning("[STARTUP] %s", w)
    if warnings:
        logger.warning(
            "[STARTUP] %d API key(s) missing — affected debaters will return errors.",
            len(warnings),
        )
    else:
        logger.info("[STARTUP] All API keys loaded. Debate engine is ready.")
    yield
    logger.info("[SHUTDOWN] Debate engine stopped.")


# ─── RATE LIMITER ─────────────────────────────────────────────────────────────
# Keyed by remote IP address.
# Change limits here or override per-route with @limiter.limit("N/period").
limiter = Limiter(key_func=get_remote_address, default_limits=["30/minute"])


# ─── APPLICATION ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Multi-LLM Debate API",
    version="1.1.0",
    description=(
        "A 3-phase debate engine that pits Gemini, Groq LLaMA, and Mistral against "
        "each other and synthesises a final answer."
    ),
    # Disable interactive docs in production — enable for development.
    docs_url=None if os.getenv("ENV", "production") == "production" else "/docs",
    redoc_url=None,
    lifespan=lifespan,
)

# Attach rate limiter + its exception handler
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


# ─── CORS ─────────────────────────────────────────────────────────────────────
# ALLOWED_ORIGINS must be a comma-separated list of exact frontend URLs in production.
# Example: https://my-app.vercel.app,https://staging.my-app.vercel.app
_raw_origins = os.getenv("ALLOWED_ORIGINS", "")
ALLOWED_ORIGINS: list[str] = [o.strip() for o in _raw_origins.split(",") if o.strip()]

if not ALLOWED_ORIGINS:
    # Dev fallback — logs a warning so it's obvious in production logs.
    ALLOWED_ORIGINS = ["*"]
    logger.warning(
        "[STARTUP] ALLOWED_ORIGINS not set — CORS is open to all origins. "
        "This is acceptable for local development but MUST be locked down before production."
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
    allow_credentials=False,  # credentials=True requires explicit origin list, not "*"
)


# ─── SECURITY HEADERS MIDDLEWARE ──────────────────────────────────────────────
@app.middleware("http")
async def security_headers(request: Request, call_next):
    """Add standard security headers to every response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


# ─── REQUEST-ID MIDDLEWARE ────────────────────────────────────────────────────
@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    """Stamp every request/response with a unique ID for distributed tracing."""
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


# ─── GLOBAL EXCEPTION HANDLER ─────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Catch-all handler that ensures no raw exception details (including API keys
    or stack traces) are ever leaked to the client.
    """
    request_id = getattr(request.state, "request_id", "unknown")
    logger.exception(
        "Unhandled exception [request_id=%s]: %s", request_id, str(exc)
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "An internal error occurred. Please try again.",
            "request_id": request_id,
        },
    )


# ─── API KEY AUTHENTICATION ───────────────────────────────────────────────────
_APP_API_KEY: str = os.getenv("APP_API_KEY", "")


def require_api_key(request: Request) -> None:
    """
    FastAPI dependency that validates the X-API-Key header.

    Auth is enforced when APP_API_KEY is set in the environment.
    If APP_API_KEY is absent (e.g. local dev with no .env entry), auth is skipped
    and a startup warning is emitted.

    Raises HTTP 401 on key mismatch.
    """
    if not _APP_API_KEY:
        return  # Auth disabled — dev mode
    client_key = request.headers.get("X-API-Key", "")
    if client_key != _APP_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )


if not _APP_API_KEY:
    logger.warning(
        "[STARTUP] APP_API_KEY is not set — endpoint authentication is DISABLED. "
        "Anyone with network access can trigger LLM calls. Set this before going live."
    )


# ─── REQUEST / RESPONSE MODELS ────────────────────────────────────────────────
class DebateRequest(BaseModel):
    """Validated payload for POST /debate."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="The debate topic or question (max 500 characters).",
        examples=["Is remote work better for productivity than office work?"],
    )

    @field_validator("query")
    @classmethod
    def sanitize_and_validate(cls, v: str) -> str:
        """
        Delegate to the adapter's validate_query() so the same sanitization
        logic runs whether calls come from the HTTP layer or programmatic callers.
        """
        try:
            return validate_query(v)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


# ─── ROUTES ───────────────────────────────────────────────────────────────────
@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns service status. No authentication required.",
    tags=["Infrastructure"],
)
async def health_check() -> HealthResponse:
    """Lightweight liveness probe — no LLM calls, no auth."""
    return HealthResponse(status="ok", service="debate-engine", version="1.1.0")


@app.post(
    "/debate",
    summary="Run a multi-LLM debate",
    description=(
        "Accepts a question and runs it through a 3-phase debate "
        "(independent positions → critiques → synthesis). "
        "Rate limited to 5 requests per minute per IP address. "
        "Requires X-API-Key header."
    ),
    tags=["Debate"],
)
@limiter.limit("5/minute")  # tighter limit on the expensive endpoint
async def start_debate(
    request: Request,  # required as first arg by slowapi
    body: DebateRequest,
    _auth: None = Depends(require_api_key),
) -> dict:
    """
    Trigger the full debate pipeline.

    Returns a dict with:
      - query: cleaned input
      - cached: True if result was served from cache
      - phase1: list of initial position dicts (one per debater)
      - phase2: list of critique/revision dicts (one per debater)
      - synthesis: final answer dict from the synthesizer model
    """
    request_id: str = getattr(request.state, "request_id", "unknown")
    logger.info("[%s] Debate requested: %s...", request_id, body.query[:50])

    try:
        result = await run_debate(body.query)
        cached_flag = result.get("cached", False)
        logger.info(
            "[%s] Debate complete. cached=%s synthesis_ok=%s",
            request_id,
            cached_flag,
            result.get("synthesis", {}).get("status") == "success",
        )
        return result

    except ValueError as exc:
        # Input failed validation (shouldn't reach here after Pydantic, but belt-and-braces)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except Exception:
        # Stack trace is logged server-side by global_exception_handler; client gets a safe message.
        logger.exception("[%s] Unexpected error in debate pipeline", request_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Debate pipeline encountered an error. Please try again.",
        )
