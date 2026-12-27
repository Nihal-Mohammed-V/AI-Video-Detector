"""FastAPI application entrypoint for VerityAI."""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.jobs import router as jobs_router
from app.api.videos import router as videos_router
from app.config import ensure_directories, settings
from app.db import init_db
from app.services.worker import job_manager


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
    }
