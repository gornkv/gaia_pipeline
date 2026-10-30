"""oMLX на Apple Silicon: отдельная установка, Affine KV и кэш префиксов в RAM."""

import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import venv

ROOT = Path(__file__).resolve().parents[2]


def install() -> None:
    if shutil.which("omlx"):
        return
    version = os.environ["BACKEND_OMLX_VERSION"]
    prefix = ROOT / "_state/cache/omlx" / version / "venv"
    os.environ["PATH"] = os.pathsep.join([str(prefix / "bin"), *os.get_exec_path()])
    runtime = ROOT / "_state/runtime/omlx"
    runtime.mkdir(parents=True, exist_ok=True)
    ready = runtime / f"install-{version}.ready"
    if ready.exists():
        return
    with (runtime / "install.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if ready.exists():
            return
        venv.EnvBuilder(with_pip=True).create(prefix)
        log = ROOT / "_state/logs/install/omlx.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as output:
            subprocess.run([str(prefix / "bin/python"), "-m", "pip", "install", "--prefer-binary",
                            f"https://github.com/jundot/omlx/archive/refs/tags/v{version}.tar.gz"], check=True,
                           stdout=output, stderr=subprocess.STDOUT)
        ready.touch()


def enrich_payload(payload: dict) -> dict:
    return payload


def hot_cache_size() -> str:
    # Считаем по всем jobs, включая ожидающие тулы, а не только по лимиту
    # одновременно обслуживаемых моделью запросов MAX_CONCURRENT_REQUESTS.
    parallel = int(os.environ["WORKER_PARALLEL"])
    # Та же эвристика, что у llama: доля занятого контекста стремится к 0.5.
    # Поправка 0.672 / sqrt(N) соответствует приближённому 99%-квантилю
    # при независимом равномерном заполнении; для реальных агентов это допущение.
    # Здесь pool — только число токенов для оценки кэша, а не резерв KV в oMLX.
    pool = int(os.environ["WORKER_MODEL_CONTEXT_LIMIT"]) * parallel * min(1, 0.5 + 0.672 / math.sqrt(parallel))
    # Переводим токены в байты KV и берём выбранную долю под вытесняемые префиксы.
    # Оценка не учитывает всю память процесса и не проверяет, хватит ли RAM машины.
    size = pool * int(os.environ["BACKEND_OMLX_KV_BYTES_PER_TOKEN"]) * float(os.environ["BACKEND_OMLX_HOT_CACHE_FACTOR"])
    # oMLX обозначает двоичные гигабайты строкой GB; округляем лимит вверх.
    hot_gb = math.ceil(size / 2**30)
    return f"{hot_gb}GB"


def run(port: int) -> None:
    install()
    from huggingface_hub import snapshot_download

    model = os.environ["WORKER_MODEL"]
    models = Path(os.environ["BACKEND_OMLX_MODEL_DIR"]).expanduser()
    model_id = model.replace("/", "--")
    snapshot_download(model, local_dir=models / model_id)
    # Конфигурация отдельна для каждого backend; общими остаются только скачанные модели.
    runtime = ROOT / "_state/runtime/omlx" / str(port)
    runtime.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "_state/logs/omlx" / str(port)
    hot = hot_cache_size()
    settings = {
        "scheduler": {
            "max_concurrent_requests": int(os.environ["BACKEND_OMLX_MAX_CONCURRENT_REQUESTS"]),
            "decode_fairness": bool(int(os.environ["BACKEND_OMLX_DECODE_FAIRNESS"])),
            "chunked_prefill": bool(int(os.environ["BACKEND_OMLX_CHUNKED_PREFILL"])),
        },
        # Не отключаем весь prefix cache: оставляем RAM-кэш, убираем SSD и GDN-sidecar.
        "cache": {"enabled": True, "hot_cache_only": True,
                  "hot_cache_write_through": False, "gdn_ssd_split_enabled": False},
        "logging": {"log_dir": str(logs)},
        "usage": {"usage_history": False},
    }
    model_settings = {
        "version": 1,
        "models": {model_id: {
            "model_alias": model,
            "model_type_override": "llm",
            "max_context_window": int(os.environ["WORKER_MODEL_CONTEXT_LIMIT"]),
            "is_pinned": True,
            "is_default": True,
            "mtp_enabled": bool(int(os.environ["BACKEND_OMLX_MTP"])),
            "turboquant_kv_enabled": True,
            "turboquant_kv_scheme": os.environ["BACKEND_OMLX_KV_FORMAT"],
            "turboquant_kv_bits": int(os.environ["BACKEND_OMLX_KV_BITS"]),
            "turboquant_skip_last": bool(int(os.environ["BACKEND_OMLX_KV_SKIP_LAST"])),
        }},
    }
    (runtime / "settings.json").write_text(json.dumps(settings))
    (runtime / "model_settings.json").write_text(json.dumps(model_settings))
    cmd = ["omlx", "serve", "--base-path", str(runtime), "--model-dir", str(models),
           "--host", "0.0.0.0", "--port", str(port), "--api-key", "local",
           "--max-concurrent-requests", os.environ["BACKEND_OMLX_MAX_CONCURRENT_REQUESTS"],
           "--hot-cache-max-size", hot, "--no-hf-cache", "--headless"]
    os.execvp(cmd[0], cmd)
