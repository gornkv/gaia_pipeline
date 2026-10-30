#!/bin/sh
cd -- "$(dirname -- "$0")/.." && \
WORKER_NAME=anton_mac_studio_omlx \
WORKER_BACKEND=omlx \
WORKER_MODEL=thederby/Qwen3.5-9B-oQ4e-fp16-mtp \
WORKER_MODEL_ALIAS=Qwen3.5-9B \
WORKER_MODEL_CONTEXT_LIMIT=262144 \
WORKER_PARALLEL=16 \
WORKER_GPU_NUM='' \
SCAFFOLD_AVG_TOKENS_PER_SECOND=10 \
SCAFFOLD_AVG_TOOL_COUNT=100 \
SCAFFOLD_AVG_TOOL_TIME=15 \
exec /opt/homebrew/bin/python3.12 -m worker
