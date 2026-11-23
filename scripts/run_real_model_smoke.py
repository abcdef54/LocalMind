"""Download a real GGUF through BE-16 and verify GPU inference plus MiniLM RAG in isolated Docker.

This optional test needs NVIDIA passthrough and internet access. It downloads the
configured default Qwen model into a fresh test volume (about 2.1 GB), plus MiniLM.
The generated project/volumes are removed afterward unless --keep is selected.
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

from run_backend_acceptance import DockerAcceptance, ROOT


class RealModelSmoke(DockerAcceptance):
    """Use the production app and llama-swap image instead of acceptance model fixtures."""

    def __init__(self, docker, keep, skip_build):
        super().__init__(docker, keep, skip_build)
        self.compose[-1] = self.docker_path(ROOT / "compose.gpu-acceptance.yaml")

    def wait_for_run(self, run_id, expected="completed"):
        """Allow the first real embedding/model load while still requiring a terminal outcome."""

        def check():
            snapshot = self.request("/api/v1/runs/" + run_id)
            if snapshot["status"] == expected:
                return snapshot
            if snapshot["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                raise RuntimeError(f"Unexpected real-model outcome: {snapshot}")

        return self.wait_until(check, seconds=180)

    def verify(self):
        """Download/call the real model, then require actual retrieval citations and persisted result."""
        source = self.request("/api/v1/capabilities")["model_downloads"]["suggested_default"]
        task = self.request("/api/v1/model-downloads", method="POST", body=source, expected=202)
        print("Real GGUF download task:", task["id"], flush=True)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            task = self.request("/api/v1/model-downloads/" + task["id"])
            if task["status"] == "completed":
                break
            if task["status"] in {"failed", "interrupted"}:
                raise RuntimeError(f"Real model download failed: {task}")
            time.sleep(2)
        else:
            raise AssertionError("Real GGUF download exceeded the 10-minute smoke-test limit")
        installed = self.request("/api/v1/models/" + task["model_id"])
        self.model_name = installed["model_name"]
        self.model_evidence = {
            key: installed[key]
            for key in ("hf_repo", "source_revision", "size_bytes", "model_name")
        }
        assert installed["status"] == "ready" and installed["source_revision"]
        self.record(
            "real Hugging Face GGUF download, registration and llama-swap config publication"
        )
        self.wait_until(
            lambda: any(
                model["id"] == self.model_name
                for model in self.request("/v1/models", base=self.inference).get("data", [])
            ),
            seconds=30,
        )
        chat = self.conversation()
        first = self.send(chat, "Reply with the single word READY.")
        answer = self.request(self.wait_for_run(first["run_id"])["result_url"])
        assert answer["content"].strip()
        print("Real GPU answer:", answer["content"][:120], flush=True)
        # WSL may report process names/memory as N/A. Match a compute PID to
        # its actual command inside this container instead of assuming GPU use.
        pids = self.command(
            "exec",
            "-T",
            "inference",
            "nvidia-smi",
            "--query-compute-apps=pid",
            "--format=csv,noheader",
            capture=True,
        ).splitlines()
        gpu_pid = None
        for pid in pids:
            pid = pid.strip()
            if pid.isdecimal():
                try:
                    command = self.command(
                        "exec", "-T", "inference", "cat", "/proc/" + pid + "/cmdline", capture=True
                    )
                except Exception:
                    continue
                if "llama-server" in command:
                    gpu_pid = pid
                    break
        assert gpu_pid is not None, "No llama-server PID in the NVIDIA compute-process list"
        self.gpu_evidence = {"llama_server_compute_pid": gpu_pid}
        self.real_gpu_verified = True
        self.record("actual Qwen GGUF inference through llama-swap on NVIDIA GPU")
        second = self.send(
            chat,
            "acceptance_rag: Use retrieve_context to find the project code in the uploaded document. Return only the project code.",
            files=[("project.txt", b"The project code is BLUE-ORCHID-742.")],
            reasoning="medium",
            group_size=2,
        )
        snapshot = self.wait_for_run(second["run_id"])
        answer = self.request(snapshot["result_url"])
        assert answer["citations"], "Real model did not call document retrieval"
        assert "BLUE-ORCHID-742" in answer["content"], answer["content"]
        assert snapshot["visualization"]["expected_candidates"] == 3
        self.real_embedding_verified = True
        self.record(
            "real CPU MiniLM embeddings, model-requested retrieval, citations and tournament selection"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--docker", default=os.getenv("DOCKER_BIN") or shutil.which("docker") or "docker"
    )
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    RealModelSmoke(args.docker, args.keep, args.skip_build).run()
