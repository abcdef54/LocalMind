#!/bin/bash

# Default fallback values
CONTEXT_LENGTH=32
PORT=18000

usage() {
  echo "Usage: $0 [-c|--context-length <positive integer>] [-p|--port <1-65535>]" >&2
}

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--context-length)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for $1" >&2
        usage
        exit 2
      fi
      CONTEXT_LENGTH="$2"
      shift 2
      ;;
    --context-length=*)
      CONTEXT_LENGTH="${1#*=}"
      shift
      ;;
    -p|--port)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for $1" >&2
        usage
        exit 2
      fi
      PORT="$2"
      shift 2
      ;;
    --port=*)
      PORT="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

if ! [[ "$CONTEXT_LENGTH" =~ ^[1-9][0-9]*$ ]]; then
  echo "Context length must be a positive integer" >&2
  usage
  exit 2
fi
if ! [[ "$PORT" =~ ^[1-9][0-9]*$ ]] || (( PORT > 65535 )); then
  echo "Port must be between 1 and 65535" >&2
  usage
  exit 2
fi

echo "Starting LocalMind Docker Containers..."
echo "----------------------------------------"
echo "Context Length  : ${CONTEXT_LENGTH}K tokens"
echo "llama-swap Port : ${PORT}"
echo "----------------------------------------"

# Expose environment variables to Docker Compose
export DEFAULT_CONTEXT_LENGTH_K="$CONTEXT_LENGTH"
export LLAMA_SWAP_PORT="$PORT"

# Use docker-compose if available, otherwise fallback to docker compose
if command -v docker-compose &> /dev/null; then
  docker-compose up --build -d
else
  docker compose up --build -d
fi
