"""Report API readiness separately from optional inference/model availability."""

import asyncio
from pathlib import Path
import tempfile

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import httpx
from sqlalchemy import text

from src.backend.operations.config import OperationSettings


def prepare_runtime_storage_directories(directories: tuple[Path, ...]) -> None:
    """Create configured upload/model/cache roots before workers start; do not load any weights.

    Args:
        directories: Shared runtime roots from validated application settings.
    """
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def verify_storage_directories_are_writable(directories: tuple[Path, ...]) -> None:
    """Create/delete a unique probe file in each storage directory without touching user data.

    Args:
        directories: Upload, model and model-cache roots configured at startup.

    Raises:
        OSError: A directory is absent, read-only or has no space for the probe.
    """
    for directory in directories:
        with tempfile.TemporaryFile(dir=directory) as probe:
            probe.write(b"localmind-readiness")
            probe.flush()


async def check_backend_dependencies(request: Request) -> tuple[bool, dict]:
    """Probe DB/storage/workers and report inference separately, without loading any model.

    Args:
        request: Root app request carrying startup's sessions, storage roots and workers.

    Returns:
        API-ready flag plus public dependency statuses. DB/storage/workers are required.
        Inference is optional: the setup UI must remain usable when no GGUF is installed
        or llama-swap is offline. Each probe is independently bounded and sanitized.
    """
    app = request.app
    settings = app.state.operation_settings

    async def bounded_probe(operation):
        """Return a safe component status without propagating private exception strings."""
        try:
            await asyncio.wait_for(operation(), settings.health_timeout_seconds)
            return {"status": "available"}
        except asyncio.TimeoutError:
            return {"status": "unavailable", "code": "CHECK_TIMEOUT"}
        except Exception:
            return {"status": "unavailable", "code": "CHECK_FAILED"}

    async def database_probe():
        """Use a short read transaction and close it before the health response is sent."""
        async with app.state.database_sessions() as session:
            await session.execute(text("SELECT 1"))

    async def storage_probe():
        """Run only disposable probe IO in a thread; a timeout never mutates app data."""
        await asyncio.to_thread(
            verify_storage_directories_are_writable, app.state.storage_directories
        )

    async def inference_probe():
        """Check the local inference API without generating text or requesting a model load."""
        async with httpx.AsyncClient(
            timeout=settings.health_timeout_seconds, trust_env=False
        ) as client:
            async with client.stream(
                "GET", app.state.inference_base_url.rstrip("/") + "/models"
            ) as response:
                response.raise_for_status()

    database, storage, inference = await asyncio.gather(
        bounded_probe(database_probe),
        bounded_probe(storage_probe),
        bounded_probe(inference_probe),
    )
    workers = {
        name: {"status": "running" if worker.is_running else "stopped"}
        for name, worker in app.state.backend_workers.items()
    }
    ready = database["status"] == storage["status"] == "available" and all(
        worker["status"] == "running" for worker in workers.values()
    )
    return ready, {
        "database": database,
        "storage": storage,
        "workers": workers,
        "inference": inference,
        "embedding_model": {"status": "lazy", "device": "cpu"},
    }


def install_health_endpoints(app: FastAPI, settings: OperationSettings) -> None:
    """Register lightweight /health/live and bounded /health/ready on the root app.

    Args:
        app: Parent application owning workers and lifespan state.
        settings: Validated operational deadlines shared with startup.
    """
    app.state.operation_settings = settings
    app.state.backend_started = False

    @app.get("/health/live", tags=["health"])
    async def get_backend_liveness():
        """Return 200 while this process can handle HTTP; never contact dependencies."""
        return JSONResponse({"status": "alive"}, headers={"Cache-Control": "no-store"})

    @app.get("/health/ready", tags=["health"])
    async def get_backend_readiness(request: Request):
        """Return 503 during startup/shutdown or required dependency failure; else return 200."""
        if not getattr(app.state, "backend_started", False):
            return JSONResponse(
                {"status": "not_ready", "code": "BACKEND_NOT_STARTED"},
                status_code=503,
                headers={"Cache-Control": "no-store"},
            )
        ready, dependencies = await check_backend_dependencies(request)
        return JSONResponse(
            {"status": "ready" if ready else "not_ready", "dependencies": dependencies},
            status_code=200 if ready else 503,
            headers={"Cache-Control": "no-store"},
        )
