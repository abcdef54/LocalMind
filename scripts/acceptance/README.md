# Backend acceptance flow

```text
python scripts/run_backend_acceptance.py
        ↓
Build production backend + explicit test fixture image
        ↓
Create unique Docker project and fresh PostgreSQL/upload/model/config/cache volumes
        ↓
HTTP tests: health → upload/RAG → tournament/SSE → pagination → recreate/persistence
        ↓
Failure/retry → cancel → SIGKILL/recovery → physical document/vector cleanup
        ↓
Report actual passed checks → remove only this test project's containers/volumes

python scripts/run_real_model_smoke.py
        ↓
Production backend + GPU llama-swap → BE-16 GGUF download → real inference
        ↓
MiniLM CPU embeddings → model-requested RAG + citations → tournament selection
        ↓
Report GPU/embedding evidence → clean isolated test data
```

See [REFERENCE.md](REFERENCE.md) for prerequisites, WSL commands and scope;
[VERIFICATION.json](VERIFICATION.json) records the verified run.
