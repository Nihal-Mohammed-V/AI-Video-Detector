"""FastAPI application entrypoint for VerityAI."""

import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import hmac
import threading
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.jobs import router as jobs_router
from app.api.videos import router as videos_router
from app.config import ensure_directories, settings
from app.db import init_db
from app.services.worker import job_manager


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by (bucket, client_ip)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def allow(self, bucket: str, client_ip: str, limit: int, window_sec: float = 60.0) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - window_sec
        key = (bucket, client_ip)
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(window_sec - (now - dq[0])) + 1)
                return False, retry_after
            dq.append(now)
            return True, 0


rate_limiter = SlidingWindowRateLimiter()


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_directories()
    init_db()
    job_manager.set_event_loop(asyncio.get_running_loop())
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Local-first multi-engine video forensics platform.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _extract_api_key(request: Request) -> str | None:
    key = request.headers.get("x-api-key")
    if key:
        return key.strip()
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


@app.middleware("http")
async def enforce_api_key_auth(request: Request, call_next):
    path = request.url.path
    if (
        settings.api_key
        and request.method != "OPTIONS"
        and path.startswith("/api/")
        and path != "/api/health"
    ):
        provided = _extract_api_key(request)
        if not provided or not hmac.compare_digest(provided, settings.api_key):
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key. Provide X-API-Key or Authorization: Bearer."},
            )
    return await call_next(request)


@app.middleware("http")
async def enforce_rate_limit(request: Request, call_next):
    path = request.url.path
    if settings.rate_limit_enabled and request.method != "OPTIONS" and path.startswith("/api/") and path != "/api/health":
        client_ip = request.client.host if request.client else "unknown"
        if path == "/api/videos/upload" and request.method == "POST":
            allowed, retry_after = rate_limiter.allow("upload", client_ip, settings.upload_rate_limit_per_minute)
        else:
            allowed, retry_after = rate_limiter.allow("api", client_ip, settings.rate_limit_per_minute)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please retry shortly."},
                headers={"Retry-After": str(retry_after)},
            )
    return await call_next(request)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


app.include_router(videos_router)
app.include_router(jobs_router)


@app.get("/api/health")
def health() -> dict[str, object]:
    """Health check and runtime capability summary."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "remote_gpu_configured": bool(settings.remote_gpu_worker_url),
        "auth_enabled": bool(settings.api_key),
        "rate_limit_enabled": settings.rate_limit_enabled,
    }
