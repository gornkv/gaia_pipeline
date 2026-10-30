import os


def enrich_payload(payload: dict) -> dict:
    return payload


def run(port: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["WORKER_GPU_NUM"]
    command = [
        "vllm", "serve", os.environ["WORKER_MODEL"],
        "--host", "127.0.0.1", "--port", str(port),
        "--max-model-len", os.environ["WORKER_MODEL_CONTEXT_LIMIT"],
        "--max-num-seqs", os.environ["WORKER_PARALLEL"],
        "--max-num-batched-tokens", os.environ["BACKEND_VLLM_BATCH_TOKENS"],
        "--gpu-memory-utilization", os.environ["BACKEND_VLLM_GPU_MEMORY_UTILIZATION"],
        "--kv-cache-dtype", os.environ["BACKEND_VLLM_KV_CACHE_DTYPE"],
        "--enable-chunked-prefill", "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
    ]
    if os.environ.get("BACKEND_VLLM_LANGUAGE_MODEL_ONLY") == "1":
        command.append("--language-model-only")
    if os.environ.get("BACKEND_VLLM_ENFORCE_EAGER") == "1":
        command.append("--enforce-eager")
    os.execvp(command[0], command)
