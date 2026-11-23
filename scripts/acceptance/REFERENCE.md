# Running backend acceptance

From the repository root, with Docker Desktop/Engine and Compose available:

```bash
python3 scripts/run_backend_acceptance.py
python3 scripts/run_real_model_smoke.py
```

If WSL integration is unavailable but Docker Desktop is running, Windows CLI works:

```bash
python3 scripts/run_backend_acceptance.py \
  --docker '/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe'
python3 scripts/run_real_model_smoke.py \
  --docker '/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe'
```

The runner translates project/build paths to Windows UNC paths with `wslpath` when
needed. No Docker socket, credentials or application volumes are mounted into tests.
Each run generates a unique `localmind-acceptance-<random>` project with ephemeral
loopback ports. It removes only that generated project's containers/volumes in finally.
`--keep` preserves the isolated stack for debugging; the report prints its project
name. `--skip-build` reuses built test/backend images. This is distinct from normal
application shutdown: never use `docker compose down -v` against valuable data.

## Deterministic lifecycle acceptance

`compose.acceptance.yaml` uses PostgreSQL 15, real Chroma, production API/workers,
real parser/download process infrastructure and nginx. Its explicit backend fixture
replaces embedding weights with deterministic vectors; an HTTP OpenAI fixture supplies
responses, real tool-call envelopes, ranking labels, deliberate failures and delays.
Production code never imports these fixtures and exposes no test-only HTTP controls.

Checks cover multipart dedup, two-file indexing, conversation-scoped RAG/citations,
high reasoning (five candidates), K=2, ordered event pages, SSE Last-Event-ID replay
through nginx, bounded history pages, data/config/cache persistence across backend
container recreation, same-run retry, cooperative cancellation and SIGKILL recovery.
The interruption test independently checks the fixture's active-inference count before
using the internal operator acknowledgement; it does not invent a public GPU-abort API.
Final deletion checks wait for actual physical bytes and every vector generation to
be gone, while historical citations still identify their deleted source.

## Real model smoke

`compose.gpu-acceptance.yaml` runs the production image with CPU embeddings and the
CUDA llama-swap image. It needs NVIDIA GPU passthrough and internet access. It requests
the configured default Qwen GGUF through the real BE-16 API (about 2.1 GB), validates
installation/revision, waits for registration, generates a real answer, then uploads
a document and requires model-requested retrieval, citations and the document's code
in the final answer. Medium reasoning generates three candidates with K=2.

GPU proof matches a PID reported by `nvidia-smi --query-compute-apps=pid` to its
`/proc/<pid>/cmdline` in the inference container. This works when WSL reports names
and per-process GPU memory as N/A. The report flags real GPU/embedding checks true
only after their assertions pass, not merely because a GPU Compose file was selected.
The smoke uses 16K context and a 256-token reply reserve; it is a functional test,
not a benchmark or claim about all models, context sizes or ranking accuracy.

## Verified 2026-10-18

- 225 regression tests passed with disposable PostgreSQL 18 and real Chroma.
- Nine Docker lifecycle groups passed on PostgreSQL 15, including actual physical cleanup.
- Real Qwen2.5-3B Q4_K_M download/inference and real MiniLM RAG/tournament passed on
  an RTX 4050 Laptop GPU (6141 MiB). Model revision/size and PID proof are recorded
  in `VERIFICATION.json`.
- Docker healthcheck port was corrected from the image's inherited 8080 to app port
  18000. No claim is made that transport cancellation aborts GPU work; uncertain runs
  still retain their admission slot until independent confirmation.
- Test stacks/volumes were removed and the temporary host PostgreSQL was stopped.
  Existing application data and model files were not used or changed.
