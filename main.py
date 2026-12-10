import os
import argparse
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

ENV_PATH = Path(__file__).parent / ".env"

DEFAULT_ENV = """\
TAVILY_KEY=
LOCAL_LLM_URL=http://localhost:18000/v1
POSTGRESQL_URL=postgresql+asyncpg://postgres:admin@localhost:5433/localmind_db
LLAMA_SWAP_CONFIG_PATH=llama_swap_config.yaml
LLAMA_SWAP_PATH_PREFIX=/models/
DEFAULT_CONTEXT_LENGTH_K=32
"""


def ensure_env_file() -> None:
    """Create a default .env file if one does not exist."""
    if not ENV_PATH.exists():
        print("No .env file found.")
        ENV_PATH.write_text(DEFAULT_ENV, encoding="utf-8")
        print(f"Created default .env file at {ENV_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start LocalMind Backend Server")
    parser.add_argument(
        "-c",
        "--context-length",
        type=int,
        help="Default context length in thousands of tokens (e.g. 16, 32)",
    )
    parser.add_argument(
        "-p",
        "--port",
        type=int,
        default=None,
        help="Override the llama-swap port (default: LOCAL_LLM_URL or 18000)",
    )
    parser.add_argument("--reload", action="store_true", help="Enable development autoreload")
    parser.add_argument(
        "--host", default="127.0.0.1", help="Backend bind address (default: loopback)"
    )
    args = parser.parse_args()
    if args.context_length is not None and args.context_length <= 0:
        parser.error("context length must be a positive integer")
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("llama-swap port must be between 1 and 65535")
    ensure_env_file()
    # Load configuration before importing the app; CLI flags below remain explicit overrides.
    load_dotenv(ENV_PATH, override=False)

    if args.context_length is not None:
        os.environ["DEFAULT_CONTEXT_LENGTH_K"] = str(args.context_length)

    if args.port is not None:
        os.environ["LOCAL_LLM_URL"] = f"http://localhost:{args.port}/v1"
    else:
        os.environ.setdefault("LOCAL_LLM_URL", "http://localhost:18000/v1")

    uvicorn.run(
        app="src.backend.app:app",
        host=args.host,
        reload=args.reload,
        reload_dirs=["src/backend"],
        port=8000,
    )
