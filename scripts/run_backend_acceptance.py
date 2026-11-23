"""Build and test an isolated Docker backend stack without touching application volumes.

Run with Python 3.10+ and Docker Compose. Uses only the Python standard library.
The test image injects deterministic embeddings and an OpenAI-compatible HTTP
fixture; PostgreSQL, Chroma, workers, parser processes, API and nginx are real.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


class DockerAcceptance:
    """Own one fresh Compose project and remove only its containers/volumes when finished.

    Args:
        docker: Docker CLI executable; Windows docker.exe is supported when invoked from WSL.
        keep: Preserve this isolated stack for debugging instead of cleaning it up.
        skip_build: Reuse previously built acceptance images.
    """

    def __init__(self, docker: str, keep: bool, skip_build: bool):
        self.docker = docker
        self.keep = keep
        self.skip_build = skip_build
        self.project = "localmind-acceptance-" + uuid4().hex[:10]
        self.compose = [
            docker,
            "compose",
            "--project-name",
            self.project,
            "--project-directory",
            self.docker_path(ROOT),
            "--file",
            self.docker_path(ROOT / "compose.acceptance.yaml"),
        ]
        self.model_name = "acceptance-model"
        self.results = []
        self.backend = ""
        self.inference = ""
        self.frontend = ""

    def docker_path(self, path: Path) -> str:
        """Translate a host path for Windows CLI; native Linux Docker keeps POSIX paths."""
        if self.docker.lower().endswith(".exe") and sys.platform == "linux":
            return subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()
        return str(path)

    def command(self, *arguments: str, capture: bool = False):
        """Run a command only against this generated test project and fail on nonzero status."""
        result = subprocess.run(
            [*self.compose, *arguments],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.STDOUT if capture else None,
            check=True,
        )
        return result.stdout.strip() if capture else None

    def endpoint(self, service: str, port: int) -> str:
        """Read the ephemeral loopback port assigned by Compose."""
        return "http://" + self.command("port", service, str(port), capture=True).splitlines()[0]

    def request(
        self,
        path: str,
        *,
        method: str = "GET",
        body=None,
        headers=None,
        expected: int = 200,
        base: str | None = None,
        raw: bool = False,
    ):
        """Send bounded HTTP to the isolated API, returning parsed JSON or response text."""
        request_headers = dict(headers or {})
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
            request_headers["Content-Type"] = "application/json"
        request = Request(
            (base or self.backend) + path, data=body, headers=request_headers, method=method
        )
        try:
            response = urlopen(request, timeout=20)
        except HTTPError as error:
            response = error
        content = response.read().decode()
        if response.code != expected:
            raise AssertionError(
                f"{method} {path}: expected {expected}, got {response.code}: {content[:500]}"
            )
        return content if raw else json.loads(content) if content else None

    def wait_until(self, check, *, seconds: float = 30):
        """Retry a side-effect-free predicate until it returns a truthy result or the deadline passes."""
        deadline = time.monotonic() + seconds
        last_error = None
        while time.monotonic() < deadline:
            try:
                result = check()
                if result:
                    return result
            except (URLError, OSError, AssertionError) as error:
                last_error = error
            time.sleep(0.1)
        raise AssertionError(f"Acceptance wait timed out: {last_error}")

    def conversation(self):
        """Create a fresh test chat and return its UUID."""
        return self.request(
            "/api/v1/conversations",
            method="POST",
            body={"title": "Docker acceptance"},
            expected=201,
        )["id"]

    def send(
        self, conversation_id, text, *, files=(), reasoning="low", client_id=None, group_size=3
    ):
        """Send a real multipart submission; files are kept in memory only until this request."""
        payload = {
            "client_submission_id": client_id or str(uuid4()),
            "content": text,
            "settings": {
                "model_name": self.model_name,
                "reasoning_mode": reasoning,
                "ranking_group_size": group_size,
                "tools_enabled": "acceptance_rag" in text,
            },
            "files_manifest": [
                {"client_file_id": str(index), "name": name, "size_bytes": len(content)}
                for index, (name, content) in enumerate(files)
            ],
        }
        boundary = "localmind-" + uuid4().hex
        chunks = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="payload"\r\n\r\n'.encode(),
            json.dumps(payload).encode(),
            b"\r\n",
        ]
        for name, content in files:
            chunks.extend(
                [
                    f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode(),
                    content,
                    b"\r\n",
                ]
            )
        chunks.append(f"--{boundary}--\r\n".encode())
        return self.request(
            f"/api/v1/conversations/{conversation_id}/submissions",
            method="POST",
            body=b"".join(chunks),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            expected=202,
        )

    def wait_for_run(self, run_id, expected="completed"):
        """Poll one persisted run, raising immediately on an unexpected terminal result."""

        def check():
            snapshot = self.request("/api/v1/runs/" + run_id)
            if snapshot["status"] == expected:
                return snapshot
            if snapshot["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                raise RuntimeError(f"Unexpected run outcome: {snapshot}")
            return None

        return self.wait_until(check)

    def record(self, name):
        """Report only completed checks; never mark a skipped real-model test successful."""
        self.results.append(name)
        print("PASS:", name, flush=True)

    def verify(self):
        """Exercise queueing, files/RAG, tournament/SSE, control paths and persistence over HTTP."""
        self.request("/health/live")
        readiness = self.request("/health/ready")
        assert readiness["status"] == "ready"
        assert len(readiness["dependencies"]["workers"]) == 4
        self.request("/api/v1/capabilities", base=self.frontend)
        self.record("health, four workers and nginx API proxy")

        chat = self.conversation()
        client_id = str(uuid4())
        files = [
            ("notes.txt", b"acceptance document marker BLUE-ORCHID-742"),
            ("notes.md", b"Another acceptance document marker from markdown."),
        ]
        submission = self.send(
            chat,
            "acceptance_rag: summarize my uploaded documents",
            files=files,
            reasoning="high",
            client_id=client_id,
            group_size=2,
        )
        duplicate = self.send(
            chat,
            "acceptance_rag: summarize my uploaded documents",
            files=files,
            reasoning="high",
            client_id=client_id,
            group_size=2,
        )
        assert duplicate["run_id"] == submission["run_id"]
        finished = self.wait_for_run(submission["run_id"])
        answer = self.request(finished["result_url"])
        assert answer["citations"] and "acceptance document marker" in answer["content"]
        assert answer["generation_metadata"]["ranking_group_size"] == 2
        assert finished["visualization"]["expected_candidates"] == 5
        self.record("multipart dedup, two-file indexing, scoped RAG, high reasoning and K=2")

        other = self.conversation()
        documents = self.request(f"/api/v1/conversations/{chat}/documents")["items"]
        document_id = documents[0]["id"]
        self.request(f"/api/v1/conversations/{other}/documents/{document_id}", expected=404)
        other_send = self.send(other, "acceptance_rag: search this empty chat")
        other_answer = self.request(self.wait_for_run(other_send["run_id"])["result_url"])
        assert not other_answer["citations"]
        assert "BLUE-ORCHID-742" not in other_answer["content"]
        self.record("document metadata and retrieval conversation isolation")

        events, after = [], 0
        while True:
            page = self.request(
                f'/api/v1/runs/{submission["run_id"]}/event-log?after={after}&limit=3'
            )
            events.extend(page["items"])
            after = page["next_after"]
            if not page["has_more"]:
                break
        sequences = [event["sequence"] for event in events]
        assert sequences == list(range(1, after + 1))
        assert sum(event["type"] == "candidate.completed" for event in events) == 5
        assert any(event["type"] == "group.completed" for event in events)
        cursor = sequences[len(sequences) // 2]
        stream = self.request(
            f'/api/v1/runs/{submission["run_id"]}/events?after=0',
            headers={"Last-Event-ID": f'{submission["run_id"]}:{cursor}'},
            raw=True,
            base=self.frontend,
        )
        replayed = [
            int(line.rsplit(":", 1)[1]) for line in stream.splitlines() if line.startswith("id: ")
        ]
        assert replayed == list(range(cursor + 1, after + 1))
        self.record("gap-free paged events and SSE reconnect through nginx")

        self.command(
            "exec",
            "-T",
            "backend",
            "python",
            "-c",
            "from pathlib import Path; [Path(p).write_text('persist') for p in ['/cache/acceptance-probe','/models/acceptance-probe','/config/acceptance-probe']]",
        )
        self.command("up", "-d", "--force-recreate", "--no-deps", "backend")
        self.backend = self.endpoint("backend", 8000)
        self.wait_until(lambda: self.request("/health/ready")["status"] == "ready", seconds=90)
        self.command(
            "exec",
            "-T",
            "backend",
            "python",
            "-c",
            "from pathlib import Path; assert all(Path(p).read_text()=='persist' for p in ['/cache/acceptance-probe','/models/acceptance-probe','/config/acceptance-probe'])",
        )
        self.request(f"/api/v1/conversations/{chat}/documents/{document_id}/content", raw=True)
        later = self.send(chat, "acceptance_rag: read the persisted documents again")
        persisted = self.request(self.wait_for_run(later["run_id"])["result_url"])
        assert persisted["citations"] and "acceptance document marker" in persisted["content"]
        first_page = self.request(f"/api/v1/conversations/{chat}/messages?limit=2")
        assert first_page["has_more"]
        second_page = self.request(
            f'/api/v1/conversations/{chat}/messages?limit=2&before={first_page["next_cursor"]}'
        )
        assert not {message["id"] for message in first_page["items"]} & {
            message["id"] for message in second_page["items"]
        }
        self.record(
            "container recreation preserves DB, uploads, Chroma, model/config/cache volumes and paged history"
        )

        failure_chat = self.conversation()
        failed_send = self.send(failure_chat, "acceptance_fail_once " + str(uuid4()))
        failed = self.wait_for_run(failed_send["run_id"], "failed")
        self.request(
            f'/api/v1/runs/{failed_send["run_id"]}/retry',
            method="POST",
            body={"expected_attempt": failed["attempt"]},
            expected=202,
        )
        recovered = self.wait_for_run(failed_send["run_id"])
        assert recovered["attempt"] == 2
        self.record("ordinary inference failure and explicit retry of the same saved run")

        cancelled_send = self.send(self.conversation(), "acceptance_slow cancel at a safe boundary")
        self.wait_until(
            lambda: self.request("/test/state", base=self.inference)["active_requests"] > 0
        )
        cancelling = self.request(
            f'/api/v1/runs/{cancelled_send["run_id"]}/cancel', method="POST", expected=202
        )
        assert cancelling["status"] == "cancel_requested" and not cancelling["compute_stopped"]
        cancelled = self.wait_for_run(cancelled_send["run_id"], "cancelled")
        assert cancelled["compute_stopped"] and cancelled["result_message_id"] is None
        self.record("cooperative cancellation waits for in-flight HTTP compute")

        interrupted_send = self.send(self.conversation(), "acceptance_interrupt worker crash")
        self.wait_until(
            lambda: self.request("/test/state", base=self.inference)["active_requests"] > 0
        )
        self.command("kill", "-s", "SIGKILL", "backend")
        time.sleep(2.2)
        self.command("up", "-d", "backend")
        self.backend = self.endpoint("backend", 8000)
        self.wait_until(lambda: self.request("/health/ready")["status"] == "ready", seconds=90)
        interrupted = self.wait_for_run(interrupted_send["run_id"], "interrupted")
        assert not interrupted["compute_stopped"]
        self.request(
            f'/api/v1/runs/{interrupted_send["run_id"]}/retry',
            method="POST",
            body={"expected_attempt": interrupted["attempt"]},
            expected=409,
        )
        self.wait_until(
            lambda: self.request("/test/state", base=self.inference)["active_requests"] == 0
        )
        # This test fixture exposes its actual active compute count. Only after
        # independently observing zero does the operator acknowledge the interruption.
        acknowledgement = """import asyncio
from uuid import UUID
from src.backend.database.session import async_session_maker
from src.backend.database.models import Run
from src.backend.execution.store import RunStore
async def confirm():
    async with async_session_maker() as session:
        run = await session.get(Run, UUID('%s'))
        owner = run.lease_owner
    assert await RunStore(async_session_maker).release_interrupted_run_slot_after_compute_stop_confirmed(UUID('%s'), expected_owner=owner)
asyncio.run(confirm())
""" % (interrupted_send["run_id"], interrupted_send["run_id"])
        self.command("exec", "-T", "backend", "python", "-c", acknowledgement)
        self.request(
            f'/api/v1/runs/{interrupted_send["run_id"]}/retry',
            method="POST",
            body={"expected_attempt": interrupted["attempt"]},
            expected=202,
        )
        self.wait_for_run(interrupted_send["run_id"])
        self.record(
            "SIGKILL recovery retains unknown-compute slot until independent acknowledgement"
        )

        for document in documents:
            self.request(
                f'/api/v1/conversations/{chat}/documents/{document["id"]}',
                method="DELETE",
                expected=204,
            )
        self.wait_until(
            lambda: not self.request(f"/api/v1/conversations/{chat}/documents")["items"]
        )
        self.request(f"/api/v1/conversations/{chat}/documents/{document_id}/content", expected=404)
        cleanup_check = """import asyncio, json
from uuid import UUID
from pathlib import Path
from sqlalchemy import select
from src.backend.database.session import async_session_maker
from src.backend.database.models import Attachment
from src.backend.indexing.resources import get_document_vector_index
ids = %s
async def check():
    async with async_session_maker() as session:
        documents = list((await session.scalars(select(Attachment).where(Attachment.id.in_([UUID(x) for x in ids])))).all())
        files_gone = all(document.cleanup_completed_at is not None and not Path(document.file_path).exists() for document in documents)
    vectors = get_document_vector_index().collection.get(where={'source_file_id': {'$in': ids}})
    print(json.dumps({'complete': files_gone and not vectors['ids']}))
asyncio.run(check())
""" % repr([document["id"] for document in documents])
        self.wait_until(
            lambda: json.loads(
                self.command("exec", "-T", "backend", "python", "-c", cleanup_check, capture=True)
            )["complete"]
        )
        historical = self.request(finished["result_url"])
        assert historical["citations"] and all(
            citation["deleted"] for citation in historical["citations"]
        )
        self.record(
            "document cleanup removes physical bytes/vectors and preserves deleted historical citations"
        )

    def run(self):
        """Build/start the generated test stack, run checks and clean up only its own volumes."""
        started = time.monotonic()
        try:
            if not self.skip_build:
                subprocess.run(
                    [
                        self.docker,
                        "build",
                        "-t",
                        "localmind-be18-backend:latest",
                        "-f",
                        self.docker_path(ROOT / "src/backend/backend.Dockerfile"),
                        self.docker_path(ROOT),
                    ],
                    check=True,
                )
                self.command("build")
            self.command("up", "-d", "--wait", "--wait-timeout", "180")
            self.backend = self.endpoint("backend", 8000)
            self.inference = self.endpoint("inference", 18000)
            self.frontend = self.endpoint("frontend", 80)
            self.verify()
        finally:
            report = {
                "project": self.project,
                "passed_checks": self.results,
                "seconds": round(time.monotonic() - started, 2),
                "real_gpu_inference": getattr(self, "real_gpu_verified", False),
                "real_embedding_weights": getattr(self, "real_embedding_verified", False),
                "gpu_evidence": getattr(self, "gpu_evidence", None),
                "model_evidence": getattr(self, "model_evidence", None),
            }
            print(json.dumps(report, indent=2), flush=True)
            try:
                if sys.exc_info()[0] is not None:
                    self.command("logs", "--no-color", "--tail", "100")
            finally:
                if not self.keep:
                    # This name is generated in __init__; production Compose is never targeted.
                    self.command("down", "--volumes", "--remove-orphans")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--docker", default=os.getenv("DOCKER_BIN") or shutil.which("docker") or "docker"
    )
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    arguments = parser.parse_args()
    DockerAcceptance(arguments.docker, arguments.keep, arguments.skip_build).run()
