FROM python:3.12-slim AS dependencies

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/cache/huggingface \
    XDG_CACHE_HOME=/cache \
    HF_HUB_ETAG_TIMEOUT=10 \
    HF_HUB_DOWNLOAD_TIMEOUT=30 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2

RUN apt-get update && apt-get install -y --no-install-recommends libpq5 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
# Embeddings run on CPU; GGUF inference runs in the separate llama-swap service.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3' \
    && pip install --no-cache-dir -r requirements.txt
FROM dependencies AS runtime
COPY ./src/backend /app/src/backend
COPY ./alembic.ini /app/alembic.ini
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.backend.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "45", "--no-access-log"]
