"""Нативный llama.cpp с выбором ускорителя: общий KV-пул и отдельный лимит каждого слота."""

import fcntl
import math
import os
import platform
import shutil
import subprocess
import tarfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
LLAMA_VERSION = "11850"
PLATFORMS = {
    ("Linux", "x86_64"): ("linux-64", "cpu_mkl_*"),
    ("Linux", "aarch64"): ("linux-aarch64", "cpu_openblas_*"),
    ("Darwin", "x86_64"): ("osx-64", "cpu_accelerate_*"),
    ("Darwin", "arm64"): ("osx-arm64", "cpu_accelerate_*"),
}


def install() -> None:
    """Обеспечивает доступность llama-server в PATH текущего процесса."""
    if shutil.which("llama-server"):
        return
    subdir, build = PLATFORMS[platform.system(), platform.machine()]
    accelerator = os.environ["BACKEND_LLAMA_ACCELERATOR"]
    directory = ROOT / "_state/cache/llama-conda"
    prefix = directory / f"{LLAMA_VERSION}-{subdir}-{accelerator}"
    # Сервер из кэша запускается по тому же имени, что и системная установка.
    os.environ["PATH"] = os.pathsep.join([str(prefix / "bin"), *os.get_exec_path()])
    runtime = ROOT / "_state/runtime/llama"
    runtime.mkdir(parents=True, exist_ok=True)
    ready = runtime / f"{prefix.name}.ready"
    if ready.exists():
        return
    with (runtime / "install.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Пока мы ждали lock, другой worker мог завершить установку.
        if ready.exists():
            return
        directory.mkdir(parents=True, exist_ok=True)
        if accelerator in {"vulkan", "cuda"}:
            architecture = {"x86_64": "x64", "aarch64": "arm64"}[platform.machine()]
            variant = "vulkan" if accelerator == "vulkan" else "cuda-12.8" if architecture == "x64" else "cuda-13.4"
            name = f"llama-b{LLAMA_VERSION}-bin-ubuntu-{variant}-{architecture}.tar.gz"
            # Готовые GPU-сборки upstream не требуют системного CUDA Toolkit или доступа к Anaconda.
            for filename in [name, *(["cudart-" + name] if accelerator == "cuda" else [])]:
                archive = directory / filename
                url = f"https://github.com/ggml-org/llama.cpp/releases/download/b{LLAMA_VERSION}/{filename}"
                with urlopen(url, timeout=120) as response, archive.open("wb") as output:
                    shutil.copyfileobj(response, output)
                with tarfile.open(archive) as package:
                    package.extractall(prefix, filter="data")
            server = next(prefix.rglob("llama-server"))
            if accelerator == "cuda":
                for library in (prefix / ("cudart-" + name.removesuffix(".tar.gz"))).iterdir():
                    library.replace(server.parent / library.name)
            if not (prefix / "bin").exists():
                (prefix / "bin").symlink_to(server.parent.relative_to(prefix), target_is_directory=True)
            ready.touch()
            return
        manager = directory / f"micromamba-{subdir}"
        if not manager.is_file():
            archive = directory / f"micromamba-{subdir}.tar.bz2"
            with urlopen(f"https://micro.mamba.pm/api/micromamba/{subdir}/latest", timeout=120) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)
            # Извлекаем только исполняемый файл, без произвольных путей из архива.
            temporary = manager.with_suffix(".tmp")
            with tarfile.open(archive) as package:
                member = package.getmember("bin/micromamba")
                if not member.isfile():
                    raise RuntimeError("Micromamba archive has no regular executable")
                with package.extractfile(member) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
            temporary.chmod(0o755)
            temporary.replace(manager)
        log_path = ROOT / "_state/logs/install/llama.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as log:
            subprocess.run([
                str(manager), "--no-rc", "--root-prefix", str(directory / "root"),
                "create", "--yes", "--prefix", str(prefix), "--override-channels",
                "--channel", "conda-forge", f"llama.cpp={LLAMA_VERSION}={build}",
            ], check=True, stdout=log, stderr=subprocess.STDOUT)
        ready.touch()


def enrich_payload(payload: dict) -> dict:
    # Пока job выполняет инструмент, другие jobs не должны переиспользовать её слот.
    payload["id_slot"] = int(os.environ["BACKEND_MODEL_SLOT_ID"])
    budget = os.environ["BACKEND_LLAMA_THINKING_BUDGET_LIMIT"]
    if budget and int(budget) > 0:
        payload["reasoning_budget_tokens"] = int(budget)
    return payload


def run(port: int) -> None:
    install()
    model = os.environ["WORKER_MODEL"]
    parallel = int(os.environ["WORKER_PARALLEL"])
    context = int(os.environ["WORKER_MODEL_CONTEXT_LIMIT"])
    context_size = os.environ.get("BACKEND_LLAMA_CONTEXT_SIZE")
    pool = int(context_size) if context_size else math.ceil(context * parallel * min(1, 0.5 + 0.672 / math.sqrt(parallel)))
    if pool < 1:
        raise ValueError("BACKEND_LLAMA_CONTEXT_SIZE must be positive")
    cmd = ["llama-server", "-hf", model,
           "--alias", model, "--api-key", "local", "--host", "127.0.0.1", "--port", str(port),
           "--ctx-size", str(pool), "--parallel", str(parallel),
           # Слоты делят один KV-пул, но каждый диалог ограничен WORKER_MODEL_CONTEXT_LIMIT.
           "--kv-unified", "--kv-unified-per-slot", str(context),
           # Continuous batching смешивает работу слотов; prompt cache переиспользует префикс.
           # Не сохраняем idle-слоты в дополнительный RAM-кэш автоматически.
           "--cont-batching", "--cache-prompt", "--no-cache-idle-slots",
           # Jinja включает шаблон модели и tools; mmproj отключён, запуск только текстовый.
           "--jinja", "--no-mmproj", "--metrics",
           # Переносим слои на WORKER_GPU_NUM; q4_0 уменьшает расход памяти KV-кэша ценой квантизации.
           "--n-gpu-layers", "99", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
           # Flash Attention снижает рабочую память; дополнительный RAM prompt-кэш отключён.
           "--flash-attn", "on", "--cache-ram", "0",
           # Не подгоняем профиль автоматически; логический batch и физический microbatch.
           "--fit", "off", "--batch-size", os.environ['BACKEND_LLAMA_BATCH_SIZE'],
           "--ubatch-size", os.environ['BACKEND_LLAMA_UBATCH_SIZE']]
    if os.environ["BACKEND_LLAMA_ACCELERATOR"] == "cpu":
        cmd.extend(["--device", "none"])
    elif os.environ["BACKEND_LLAMA_ACCELERATOR"] == "cuda":
        # Отсутствующий CUDA-драйвер должен останавливать запуск, а не включать CPU inference.
        cmd.extend(["--device", "CUDA0"])
    # На CUDA выбираем ту же WORKER_GPU_NUM, для которой worker удерживает блокировку.
    if os.environ["WORKER_GPU_NUM"]:
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["WORKER_GPU_NUM"]
    # Заменяем процесс Python сервером: PID и группа процессов сохраняются для остановки worker.
    os.execvp(cmd[0], cmd)
