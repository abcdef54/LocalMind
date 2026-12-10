import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent

UPLOAD_DIR = PROJECT_ROOT / ".uploads"

VECTOR_DB_PERSIST_DIR = UPLOAD_DIR / "chroma"

DEFAULT_RANKING_GROUP_SIZE = 3
MAX_RANKING_GROUP_SIZE = 7


LLAMA_SWAP_CONFIG_PATH = PROJECT_ROOT / os.getenv(
    "LLAMA_SWAP_CONFIG_PATH", "llama_swap_config.yaml"
)
LLAMA_SWAP_PATH_PREFIX = os.getenv("LLAMA_SWAP_PATH_PREFIX", "/models/")


def _positive_context_length_k() -> int:
    raw_value = os.getenv("DEFAULT_CONTEXT_LENGTH_K", "32")
    try:
        value = int(raw_value)
    except ValueError:
        raise ValueError("DEFAULT_CONTEXT_LENGTH_K must be a positive integer") from None
    if value <= 0:
        raise ValueError("DEFAULT_CONTEXT_LENGTH_K must be a positive integer")
    return value


DEFAULT_CONTEXT_LENGTH_K = _positive_context_length_k()

DEFAULT_MODEL_REPO_ID = "Qwen/Qwen2.5-3B-Instruct-GGUF"
DEFAULT_MODEL_GGUF_FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
