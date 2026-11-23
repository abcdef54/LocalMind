"""Start the local API and its four durable background workers."""

from contextlib import AsyncExitStack, asynccontextmanager
import asyncio
import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.backend.api.application import install_api_foundation
from src.backend.database.session import upgrade_database_schema, async_session_maker
from src.backend.execution.config import ExecutorSettings
from src.backend.execution.store import RunStore
from src.backend.execution.handler import GenerateReply
from src.backend.memory.config import MemorySettings
from src.backend.execution.worker import RunExecutor
from src.backend.indexing.config import IndexingSettings
from src.backend.indexing.resources import get_document_vector_index
from src.backend.uploads.document_cleanup import DocumentCleanupWorker
from src.backend.indexing.store import IndexingStore
from src.backend.indexing.worker import IndexingWorker
from src.backend.uploads.config import UploadSettings
from src.backend.uploads.storage import remove_orphaned_upload_batches, run_file_operation
from src.backend.routes import conversation_router
from src.backend.routes.dependencies import get_ai
from src.backend.model_management.config import ModelManagementSettings
from src.backend.model_management.store import ModelRegistry
from src.backend.model_management.worker import ModelDownloadWorker
from src.backend.operations.config import OperationSettings
from src.backend.operations.health import (
    install_health_endpoints,
    prepare_runtime_storage_directories,
)

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Migrate storage, open lazy resources and start workers with cleanup on partial startup failure.

    Args:
        app: Root API application; state exposes dependencies to readiness checks.

    Yields:
        None after all four polling workers have started. GGUF downloads and MiniLM
        weight loading never run during startup. Existing indexing/retrieval operations
        load embeddings on demand in their native threads and reuse persistent cache.

    Database startup is bounded. Each worker is registered for shutdown before start,
    so any later initialization/serving error still stops every earlier worker.
    During shutdown readiness becomes false before stopping admission and workers.
    """
    operations = OperationSettings.from_environment()
    executor_settings = ExecutorSettings.from_environment()
    upload_settings = UploadSettings.from_environment()
    indexing_settings = IndexingSettings.from_environment()
    memory_settings = MemorySettings.from_environment()
    model_settings = ModelManagementSettings.from_environment()
    app.state.operation_settings = operations
    app.state.backend_started = False
    app.state.database_sessions = async_session_maker
    app.state.inference_base_url = os.getenv("LOCAL_LLM_URL", "http://localhost:18000/v1")
    cache_root = Path(os.getenv("HF_HOME", str(Path.home() / ".cache/huggingface")))
    app.state.storage_directories = (upload_settings.root, model_settings.root, cache_root)
    try:
        logger.info("backend_startup stage=migrations")
        await asyncio.wait_for(upgrade_database_schema(), operations.database_startup_seconds)
        await run_file_operation(prepare_runtime_storage_directories, app.state.storage_directories)
        async with async_session_maker() as session:
            await asyncio.wait_for(
                remove_orphaned_upload_batches(
                    session,
                    upload_settings.root,
                    upload_settings.orphan_grace_seconds,
                ),
                operations.database_startup_seconds,
            )
        vector_index = await run_file_operation(get_document_vector_index)
        ai = get_ai()
        executor = RunExecutor(
            RunStore(async_session_maker),
            handler=GenerateReply(async_session_maker, ai, memory_settings),
            settings=executor_settings,
        )
        indexer = IndexingWorker(
            IndexingStore(async_session_maker),
            vector_index,
            upload_settings.root / "indexing_locks",
            settings=indexing_settings,
        )
        cleanup = DocumentCleanupWorker(async_session_maker, vector_index, upload_settings.root)
        model_worker = ModelDownloadWorker(ModelRegistry(async_session_maker, model_settings))
        app.state.run_executor = executor
        app.state.indexing_worker = indexer
        app.state.document_cleanup_worker = cleanup
        app.state.model_download_worker = model_worker
        app.state.backend_workers = {
            "model_downloads": model_worker,
            "indexing": indexer,
            "document_cleanup": cleanup,
            "inference_runs": executor,
        }
        async with AsyncExitStack() as shutdown:
            for name, worker in app.state.backend_workers.items():
                shutdown.push_async_callback(worker.stop)
                await worker.start()
                logger.info("worker_started worker=%s", name)
            app.state.backend_started = True
            logger.info("backend_startup stage=ready")
            try:
                yield
            finally:
                app.state.backend_started = False
                logger.info("backend_shutdown stage=stopping_workers")
    except Exception as error:
        logger.error("backend_lifecycle_failed exception_type=%s", type(error).__name__)
        raise
    finally:
        app.state.backend_started = False
        logger.info("backend_shutdown stage=finished")


app = FastAPI(lifespan=lifespan)
operations = OperationSettings.from_environment()
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(operations.cors_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "HEAD", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "X-Request-ID", "Idempotency-Key", "Last-Event-ID"],
    expose_headers=["X-Request-ID"],
)
install_health_endpoints(app, operations)
app.include_router(conversation_router)
install_api_foundation(app)
