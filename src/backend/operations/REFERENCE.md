# Local operations reference

## Health and lifecycle

`GET /health/live` returns 200 without contacting external dependencies.
`GET /health/ready` returns 503 before startup/during shutdown, for DB/storage errors,
or if a worker polling task has exited. Each DB/storage/inference probe has its own
`HEALTH_TIMEOUT_SECONDS` deadline (default 2). Responses never expose private paths,
credentials or raw exception messages, and use `Cache-Control: no-store`.

Readiness means the API/setup functions are ready. An offline llama-swap is reported
under `dependencies.inference` but does not prevent installing/configuring models.
It does not load a GGUF, test generation or prove tool compatibility. Embeddings are
reported as lazy CPU resources; weights load on the first indexing/retrieval call in
an existing native IO thread. Startup does not download MiniLM or a default GGUF.
A failed first embedding load fails its indexing task instead of inventing vectors.

Database migrations have a 30-second default startup deadline. Invalid settings fail
before worker admission. AsyncExitStack registers each stop callback before start;
partial startup and serving exceptions still stop all previously started workers.
No work is silently transferred to a second worker/process after unknown GPU compute.
Existing run interruption/lease and native filesystem-lock guarantees remain in use.

## Origins, public-web policy and logs

`CORS_ORIGINS` is an exact comma-separated list. Defaults allow localhost/127.0.0.1
on ports 5500 and 5173. Wildcards, URL credentials and paths are rejected; browser
credentials are disabled. CORS is not authentication. This remains a personal local
app; production port mappings bind loopback, and host `main.py` defaults to loopback.
LAN/public access and multiuser auth remain separate work.

`fetch_web_page` allows HTTP(S) on ports 80/443 only. It checks literal IPs and all
addresses returned by the resolver actually used by aiohttp's connector, preserving
TLS hostname verification without a separate DNS preflight/rebinding window. Any
nonpublic/mixed answer set is rejected. Legacy numeric/octal/hex IPv4 spellings are
normalized and checked before the connector can treat them as direct IPs. Every redirect is checked, up to three.
Proxy environment credentials and cookies are disabled. A shared 15-second deadline,
2 MiB streaming byte cap, text-only content types and 12000-character output cap bound
requests. HTML parsing runs in a bounded native thread instead of blocking API
requests; it performs no persistent mutation if a deadline expires. Compressed responses are rejected to prevent unbounded decompression.
Local/private/link-local/metadata/multicast destinations are not configurable exceptions.

Web-search output is bounded and errors are sanitized; queries and raw exceptions
are no longer printed. Backend request logs include request ID, method, path, status
and duration; query strings, prompts, answers, tool contents and passwords are omitted.
Graph diagnostics retain candidate IDs/counts/round metrics and question length,
not question text or raw unparseable ranker responses. Token diagnostic estimation
never downloads a tokenizer. Uvicorn access logs are disabled in Docker because the
request middleware already writes correlation logs without URL query strings.

Implementation references: [aiohttp resolver/connector documentation](https://docs.aiohttp.org/en/stable/client_advanced.html)
and [Compose startup ordering](https://docs.docker.com/compose/how-tos/startup-order/).

## Docker and development

Run `docker compose up --build -d`. `.env` is optional in Compose; it supplies internal
DB/inference URLs. Host development can copy `.env.example` if needed, then run
`python main.py --reload`. `-p` remains the llama-swap port; `--host` controls backend
binding. `.env` is read before app imports; explicit `-p`/`-c` override its values. The database's host port is 5433; backend is 8000, frontend 5500 and inference
18000. Docker's backend binds 0.0.0.0 inside its container, with one Uvicorn process
and no autoreload. A 60-second stop grace allows worker cleanup.

Persistent data: PostgreSQL named volume; bind-mounted `.uploads` (including Chroma);
bind-mounted GGUF directory/config; named `model_cache` at `/cache` with HF_HOME set
to `/cache/huggingface`. Restart/recreate does not delete them. Use `docker compose down`
for normal shutdown, never `down -v` unless deliberately deleting data. PyTorch is
installed from its CPU wheel index; NVIDIA inference belongs to llama-swap, not the
embedding process. First document indexing may download MiniLM into the persistent
cache; later restarts reuse it.

The llama-swap image contains a healthcheck for port 8080; Compose overrides it to
18000, matching this app's listen configuration. Nginx waits for backend readiness,
resolves the backend through Docker DNS, disables request/SSE buffering and delegates
upload byte enforcement to the backend so proxy limits do not drift from capabilities.

Deterministic and real-GPU acceptance commands/coverage are documented in
`scripts/acceptance/README.md`. Neither test stack mounts the application's data.
