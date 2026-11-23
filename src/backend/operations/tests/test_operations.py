"""Verify operational lifecycle, health, browser origins and public-web policy without live services."""

import asyncio
from contextlib import asynccontextmanager
import socket
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from src.backend.operations.config import OperationSettings
from src.backend.operations.health import install_health_endpoints
from src.backend.operations.web_fetch import (
    MAX_WEB_BYTES,
    PublicWebResolver,
    WebFetchPolicyError,
    check_address_is_public,
    fetch_public_web_page,
    validate_public_web_url,
)


class OperationConfigAndHealthTests(unittest.TestCase):
    """Test local origins and public health responses without connecting to application databases."""

    def test_cors_requires_explicit_origins_and_no_credentials(self):
        """Configured development origins receive CORS headers; unrelated sites and wildcards do not."""
        for origins in [
            ("*",),
            ("http://localhost:5173/path",),
            ("http://user:pass@example.com",),
            ("file:///tmp",),
        ]:
            with self.assertRaises(ValueError):
                OperationSettings(cors_origins=origins)
        settings = OperationSettings()
        app = FastAPI()
        install_health_endpoints(app, settings)
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_credentials=False,
            allow_methods=["GET"],
            allow_headers=["Last-Event-ID"],
        )
        with TestClient(app) as client:
            valid = client.options(
                "/health/live",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "Last-Event-ID",
                },
            )
            blocked = client.options(
                "/health/live",
                headers={
                    "Origin": "https://unrelated.example",
                    "Access-Control-Request-Method": "GET",
                },
            )
        self.assertEqual(valid.status_code, 200)
        self.assertNotIn("access-control-allow-credentials", valid.headers)
        self.assertEqual(blocked.status_code, 400)
        self.assertNotIn("access-control-allow-origin", blocked.headers)

    def test_liveness_needs_no_dependencies_and_starting_is_not_ready(self):
        """An HTTP process is alive even when startup is incomplete or its database is unavailable."""
        app = FastAPI()
        install_health_endpoints(app, OperationSettings())
        with TestClient(app) as client:
            self.assertEqual(client.get("/health/live").json(), {"status": "alive"})
            response = client.get("/health/ready")
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.headers["cache-control"], "no-store")

    def healthy_app(self, *, execute=None, inference_error=None, timeout=1):
        """Construct dependency stand-ins and a real temporary storage probe for health tests."""
        app = FastAPI()
        install_health_endpoints(app, OperationSettings(health_timeout_seconds=timeout))
        app.state.backend_started = True
        app.state.backend_workers = {"test-worker": SimpleNamespace(is_running=True)}
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        app.state.storage_directories = (Path(temporary.name),)
        app.state.inference_base_url = "http://unused/v1"
        session = SimpleNamespace(execute=execute or AsyncMock())

        @asynccontextmanager
        async def sessions():
            yield session

        app.state.database_sessions = sessions
        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client, side_effect=inference_error)
        client.__aexit__ = AsyncMock(return_value=False)
        response = SimpleNamespace(raise_for_status=lambda: None)
        stream = MagicMock()
        stream.__aenter__ = AsyncMock(return_value=response)
        stream.__aexit__ = AsyncMock(return_value=False)
        client.stream.return_value = stream
        return app, client

    def test_inference_is_optional_for_setup_api_readiness(self):
        """An offline llama-swap does not prevent the UI from installing/configuring models."""
        app, inference = self.healthy_app(inference_error=OSError("private endpoint details"))
        with patch(
            "src.backend.operations.health.httpx.AsyncClient", return_value=inference
        ), TestClient(app) as client:
            response = client.get("/health/ready")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["dependencies"]["inference"]["status"], "unavailable")
        self.assertNotIn("private", response.text)

    def test_readiness_rejects_dead_worker_and_database_timeout(self):
        """Readiness bounds dependency waits and reports safe error codes without private exceptions."""

        async def blocked_database(*args):
            await asyncio.sleep(5)

        app, inference = self.healthy_app(execute=blocked_database, timeout=0.03)
        app.state.backend_workers["test-worker"].is_running = False
        with patch(
            "src.backend.operations.health.httpx.AsyncClient", return_value=inference
        ), TestClient(app) as client:
            response = client.get("/health/ready")
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(response.json()["dependencies"]["database"]["code"], "CHECK_TIMEOUT")
        self.assertEqual(
            response.json()["dependencies"]["workers"]["test-worker"]["status"], "stopped"
        )

    def test_embedding_client_does_not_load_weights_until_used(self):
        """Creating the resource for startup performs no embedding download or inference."""
        from src.backend.indexing.resources import LazyCPUEmbeddingModel

        delegate = MagicMock()
        delegate.embed_documents.return_value = [[1.0]]
        delegate.embed_query.return_value = [1.0]
        module = SimpleNamespace(HuggingFaceEmbeddings=MagicMock(return_value=delegate))
        with patch.dict("sys.modules", {"langchain_huggingface": module}):
            model = LazyCPUEmbeddingModel()
            module.HuggingFaceEmbeddings.assert_not_called()
            self.assertEqual(model.embed_documents(["text"]), [[1.0]])
            self.assertEqual(model.embed_query("query"), [1.0])
            module.HuggingFaceEmbeddings.assert_called_once()


class PublicWebPolicyTests(unittest.IsolatedAsyncioTestCase):
    """Test destination/DNS/redirect/body limits without real public web requests."""

    async def test_blocks_private_literals_credentials_protocols_and_ports(self):
        for url in [
            "http://127.0.0.1",
            "http://[::1]",
            "http://[::ffff:127.0.0.1]",
            "http://169.254.169.254/latest/meta-data",
            "http://10.0.0.1",
            "http://localhost",
            "http://service.internal",
            "http://user:pass@example.com",
            "file:///etc/passwd",
            "http://example.com:5432",
        ]:
            with self.subTest(url=url), self.assertRaises(WebFetchPolicyError):
                validate_public_web_url(url)
        self.assertEqual(
            validate_public_web_url("https://example.com/page#section"), "https://example.com/page"
        )
        for address in [
            "127.0.0.1",
            "192.168.1.1",
            "169.254.1.1",
            "::1",
            "::ffff:10.0.0.1",
            "224.0.0.1",
        ]:
            with self.assertRaises(WebFetchPolicyError):
                check_address_is_public(address)

    async def test_connector_resolver_rejects_private_or_mixed_dns_answers(self):
        resolver = PublicWebResolver()
        try:
            for answers in [[{"host": "127.0.0.1"}], [{"host": "8.8.8.8"}, {"host": "10.0.0.1"}]]:
                with patch(
                    "aiohttp.resolver.ThreadedResolver.resolve", AsyncMock(return_value=answers)
                ):
                    with self.assertRaises(WebFetchPolicyError):
                        await resolver.resolve("example.com", 443, socket.AF_UNSPEC)
            public = [{"host": "8.8.8.8"}]
            with patch("aiohttp.resolver.ThreadedResolver.resolve", AsyncMock(return_value=public)):
                self.assertEqual(await resolver.resolve("example.com", 443), public)
        finally:
            await resolver.close()

    def response(
        self,
        *,
        status=200,
        headers=None,
        content=b"<html><body>Hello<script>secret</script></body></html>",
        content_type="text/html"
    ):
        """Build a bounded async response stand-in used by the real fetch loop."""

        async def chunks(size):
            for start in range(0, len(content), size):
                yield content[start : start + size]

        response = SimpleNamespace(
            status=status,
            headers=headers or {},
            content_type=content_type,
            content_length=None,
            charset="utf-8",
            raise_for_status=lambda: None,
            content=SimpleNamespace(iter_chunked=chunks),
        )
        context = MagicMock()
        context.__aenter__ = AsyncMock(return_value=response)
        context.__aexit__ = AsyncMock(return_value=False)
        return context

    async def fetch_with_responses(self, responses):
        """Run production policy with fake HTTP; no connector actually opens sockets."""
        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.get.side_effect = responses
        with patch("src.backend.operations.web_fetch.aiohttp.TCPConnector"), patch(
            "src.backend.operations.web_fetch.aiohttp.ClientSession", return_value=client
        ) as factory:
            result = await fetch_public_web_page("https://example.com/article")
            self.assertFalse(factory.call_args.kwargs["trust_env"])
            self.assertFalse(factory.call_args.kwargs["auto_decompress"])
            return result

    async def test_redirect_to_private_network_is_rejected_before_next_request(self):
        with self.assertRaises(WebFetchPolicyError):
            await self.fetch_with_responses(
                [self.response(status=302, headers={"Location": "http://169.254.169.254/"})]
            )

    async def test_redirect_loops_are_bounded(self):
        with self.assertRaises(WebFetchPolicyError):
            await self.fetch_with_responses(
                [self.response(status=302, headers={"Location": "/again"}) for _ in range(4)]
            )

    async def test_byte_and_compression_limits_apply_before_parsing(self):
        with self.assertRaises(WebFetchPolicyError):
            await self.fetch_with_responses([self.response(content=b"x" * (MAX_WEB_BYTES + 1))])
        with self.assertRaises(WebFetchPolicyError):
            await self.fetch_with_responses([self.response(headers={"Content-Encoding": "gzip"})])
        with self.assertRaises(WebFetchPolicyError):
            await self.fetch_with_responses([self.response(content_type="application/pdf")])

    async def test_extracts_bounded_text_without_script_contents(self):
        self.assertEqual(await self.fetch_with_responses([self.response()]), "Hello")
        text = await self.fetch_with_responses(
            [self.response(content=b"x" * 14000, content_type="text/plain")]
        )
        self.assertEqual(len(text), 12000)

    async def test_slow_html_parsing_does_not_block_the_api_deadline(self):
        """A bounded native parse can finish later without blocking the event loop or mutating storage."""
        import threading

        release = threading.Event()

        def blocked_parser(*args):
            release.wait(timeout=1)
            return "late parsed text"

        with patch(
            "src.backend.operations.web_fetch.extract_readable_text_from_web_response",
            side_effect=blocked_parser,
        ), patch("src.backend.operations.web_fetch.WEB_TIMEOUT_SECONDS", 0.03):
            try:
                with self.assertRaises(asyncio.TimeoutError):
                    await self.fetch_with_responses([self.response()])
            finally:
                release.set()


class StartupFailureTests(unittest.IsolatedAsyncioTestCase):
    """Verify partially started workers cannot outlive a failed application startup."""

    async def test_partial_worker_start_failure_stops_every_started_worker(self):
        from src.backend import app as application
        from fastapi import FastAPI

        workers = [SimpleNamespace(start=AsyncMock(), stop=AsyncMock()) for _ in range(4)]
        model, indexer, cleanup, executor = workers
        indexer.start.side_effect = RuntimeError("indexing startup failed")
        session_context = MagicMock()
        session_context.__aenter__ = AsyncMock(return_value=object())
        session_context.__aexit__ = AsyncMock(return_value=False)
        app = FastAPI()
        with patch.object(application, "upgrade_database_schema", AsyncMock()), patch.object(
            application, "remove_orphaned_upload_batches", AsyncMock()
        ), patch.object(application, "prepare_runtime_storage_directories"), patch.object(
            application, "async_session_maker", return_value=session_context
        ), patch.object(
            application, "get_document_vector_index"
        ), patch.object(
            application, "get_ai"
        ), patch.object(
            application, "ModelDownloadWorker", return_value=model
        ), patch.object(
            application, "IndexingWorker", return_value=indexer
        ), patch.object(
            application, "DocumentCleanupWorker", return_value=cleanup
        ), patch.object(
            application, "RunExecutor", return_value=executor
        ):
            with self.assertRaisesRegex(RuntimeError, "indexing startup failed"):
                async with application.lifespan(app):
                    self.fail("Failed startup must never serve requests")
        model.stop.assert_awaited_once()
        indexer.stop.assert_awaited_once()
        cleanup.start.assert_not_awaited()
        executor.start.assert_not_awaited()
        self.assertFalse(app.state.backend_started)

    async def test_database_startup_timeout_does_not_start_workers(self):
        from src.backend import app as application

        async def blocked():
            await asyncio.sleep(10)

        app = FastAPI()
        with patch.object(application, "upgrade_database_schema", blocked), patch.object(
            application.OperationSettings,
            "from_environment",
            return_value=OperationSettings(database_startup_seconds=0.02),
        ), patch.object(application, "RunExecutor") as executor:
            with self.assertRaises(asyncio.TimeoutError):
                async with application.lifespan(app):
                    self.fail("Timed-out startup must not serve requests")
        executor.assert_not_called()
        self.assertFalse(app.state.backend_started)
