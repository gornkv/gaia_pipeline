#!/bin/sh
cd -- "$(dirname -- "$0")/.." && \
WORKER_BACKEND=omlx \
WORKER_MODEL=thederby/Qwen3.5-9B-oQ4e-fp16-mtp \
WORKER_MODEL_CONTEXT_LIMIT=262144 \
WORKER_PARALLEL=20 \
exec .venv/bin/python -m backends.omlx 8000
