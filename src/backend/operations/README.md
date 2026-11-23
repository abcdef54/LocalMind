# Backend operation flow

```text
app.py reads/validates settings
        ↓
Migrate DB with startup deadline → prepare storage → open Chroma + lazy CPU embeddings
        ↓
Start model download / indexing / cleanup / inference workers
        ↓
/health/live → process can answer HTTP
/health/ready → DB + storage + worker polling tasks available
                inference availability reported separately for the setup UI
        ↓
Shutdown or partial startup failure → readiness false → stop every started worker

Web tool → validate public URL → connector validates actual DNS answers
        ↓
Check each redirect → read bounded text → return bounded content or safe error
```
