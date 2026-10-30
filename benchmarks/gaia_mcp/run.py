import asyncio
import fcntl
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import venv
from datetime import datetime
from pathlib import Path
from textwrap import dedent
from typing import Literal

from inspect_ai import Task, task
from inspect_ai.agent import AgentPrompt, AgentSubmit, react
from inspect_ai.hooks import Hooks, SampleEnd, SampleEvent, hooks
from inspect_ai.scorer import value_to_float
from inspect_ai.tool import MCPServer, ToolDef, ToolError, mcp_server_http, mcp_server_stdio
from inspect_evals.gaia.gaia import gaia as upstream_gaia

from benchmarks.gaia_mcp.skills import install_skill, selected_skills

ROOT = Path(__file__).resolve().parents[2]



@hooks(name="gaia_mcp_metrics", description="Передаёт результат benchmark и отдельные вызовы tools")
class JobMetrics(Hooks):
    def __init__(self):
        self.calls = {}
        self.result = None
        self.score = None
        self.error = None

    def tool_event(self, event):
        data = event.model_dump(mode="json")
        completed = data["completed"]
        error = data["error"]
        duration = None if completed is None else (datetime.fromisoformat(completed.replace("Z", "+00:00")) - datetime.fromisoformat(data["timestamp"].replace("Z", "+00:00"))).total_seconds()
        # Размеры — байты JSON UTF-8 аргументов и результата с ошибкой, без сетевых заголовков.
        self.calls[data["uuid"]] = {
            "call_id": data["uuid"], "name": data["function"], "started_at": data["timestamp"],
            "duration_seconds": duration, "time_limit_seconds": float(os.environ["WORKER_TOOL_TIMEOUT"]),
            "status": "running" if completed is None else "timeout" if error and error["type"] == "timeout" else "error" if error else "success",
            "error": error,
            "request_bytes": len(json.dumps(data["arguments"], ensure_ascii=False).encode("utf-8")),
            "response_bytes": None if completed is None else len(json.dumps({"result": data["result"], "error": error}, ensure_ascii=False).encode("utf-8")),
        }

    def save(self):
        logs = Path(os.environ["INSPECT_LOG_DIR"]).parent
        for path, value in [
            (logs / "calls.json", list(self.calls.values())),
            (logs / "benchmark.json", {"result": self.result, "score": self.score, "error": self.error}),
        ]:
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(value), encoding="utf-8")
            temporary.replace(path)

    async def on_sample_event(self, data: SampleEvent) -> None:
        if data.event.event == "tool":
            # Повторное уведомление обновляет тот же вызов, а не создаёт ещё один.
            self.tool_event(data.event)
            self.save()

    async def on_sample_end(self, data: SampleEnd) -> None:
        events = [event.model_dump(mode="json") for event in data.sample.events]
        for event in data.sample.events:
            if event.event == "tool":
                self.tool_event(event)
        scores = [score.value for score in data.sample.scores.values()]
        overflow = any(event["event"] == "model" and re.search(r"request \(\d+ tokens\).*context size", str(event.get("error") or "")) for event in events)
        # Inspect возвращает переполнение как остановку модели, а не как исключение.
        last_model = next((event for event in reversed(events) if event["event"] == "model"), {})
        overflow = overflow or any(choice["stop_reason"] == "model_length" for choice in last_model.get("output", {}).get("choices", []))
        timed_out = any(event["event"] == "sample_limit" and event["type"] == "time" for event in events)
        self.result = "context_overflow" if overflow else "timeout" if timed_out else "sample_error" if data.sample.error else "solved" if any(
            value == "C" or value is True or isinstance(value, (int, float)) and value > 0 for value in scores
        ) else "unsolved"
        self.score = value_to_float()(scores[0]) if scores and not data.sample.error and not overflow else None
        self.error = "sample_time_limit" if timed_out else "model:context_overflow" if overflow else "benchmark:exception" if data.sample.error else None
        if data.sample.error and not timed_out:
            reason = re.search(r"\b(?:model|backend|inspect|benchmark):[a-z_]+\b", data.sample.error.message)
            if reason:
                self.error = reason.group()
            elif "chat_choices_from_openai" in (getattr(data.sample.error, "traceback", None) or ""):
                self.error = "inspect:response_format"
        self.save()


def timed_tool(tool, seconds: float):
    # Сохраняем описание и параметры инструмента; таймаут становится наблюдаемой моделью ошибкой.
    @functools.wraps(tool)
    async def execute(*args, **kwargs):
        try:
            async with asyncio.timeout(seconds):
                return await tool(*args, **kwargs)
        except TimeoutError as error:
            raise ToolError(f"Tool timed out after {seconds:g} seconds; try another approach.") from error
    return execute


async def guard_repetition(state):
    limit = int(os.environ['BENCHMARK_GAIA_MCP_MAX_CONSECUTIVE_REPEATS'])
    if limit < 1:
        raise ValueError("BENCHMARK_GAIA_MCP_MAX_CONSECUTIVE_REPEATS must be positive")
    no_tools = 0
    signatures = []
    results = {
        message.tool_call_id: (message.text, str(message.error) if message.error else None)
        for message in state.messages if message.role == "tool"
    }
    for message in reversed(state.messages):
        if message.role != "assistant":
            continue
        calls = message.tool_calls
        if calls and any(call.id not in results for call in calls):
            break
        signature = json.dumps(
            [(call.function, call.arguments, results[call.id]) for call in calls] if calls else message.text.strip(),
            sort_keys=True, ensure_ascii=False,
        )
        signatures.append(signature)
    for period in range(1, len(signatures) // limit + 1):
        if all(signatures[i] == signatures[i % period] for i in range(period * limit)):
            raise RuntimeError(f"benchmark:repeated_actions: Agent stalled: {limit} consecutive identical action sequences (period={period})")
    for message in reversed(state.messages):
        if message.role != "assistant":
            continue
        if message.tool_calls:
            break
        no_tools += 1
        if no_tools >= limit:
            raise RuntimeError(f"benchmark:no_tool_calls: Agent stalled: {no_tools} consecutive responses without tool calls")
    return True


class TimedServer(MCPServer):
    def __init__(self, server, seconds, names=None, bash=False):
        self.server, self.seconds, self.names, self.bash = server, seconds, names, bash

    async def __aenter__(self):
        await self.server.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self.server.__aexit__(*args)

    async def tools(self):
        tools = await self.server.tools()
        return [ToolDef(timed_tool(bash_command(tool) if self.bash else tool, self.seconds)).as_tool()
                for tool in tools if self.names is None or ToolDef(tool).name in self.names]


def bash_command(tool):
    @functools.wraps(tool)
    async def execute(command: str):
        # Сторонний shell-сервер использует /bin/sh; GAIA ожидает именно Bash.
        response = await tool(command=f"bash --login -c {shlex.quote(command)}")
        result = json.loads(response[0].text)
        # Shell MCP возвращает ненулевой код как обычный JSON; сохраняем ошибку и в Inspect.
        if result["return_code"]:
            raise ToolError(f"Command exited with code {result['return_code']}.\n{result['output']}")
        return result["output"]
    return execute


def selected_tools(seconds):
    config = json.loads(Path(os.environ["BENCHMARK_GAIA_MCP_CONFIG"]).read_text())
    selected = [name.strip() for name in os.environ["BENCHMARK_GAIA_MCP_SERVERS"].split(",") if name.strip()]
    workspace = Path(os.environ["XDG_RUNTIME_DIR"]) / "shared_files"
    workspace.mkdir(parents=True, exist_ok=True)
    sources = []
    for name in selected:
        spec = expand_config(config[name])
        if "url" in spec:
            server = mcp_server_http(name=name, url=spec["url"], headers=spec.get("headers"), sse_read_timeout=seconds)
        else:
            env = os.environ | {"PATH": f"{ROOT}/_state/cache/gaia_mcp/venv/bin{os.pathsep}{os.environ['PATH']}"} | spec.get("env", {})
            server = mcp_server_stdio(name=name, command=spec["command"], args=spec.get("args"),
                                      cwd=workspace, env=env)
        sources.append(TimedServer(server, seconds, spec.get("tools"), bash=name == "bash"))
    return sources + [timed_tool(tool, seconds) for tool in selected_skills()]


def expand_config(value):
    if isinstance(value, dict):
        return {key: expand_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_config(item) for item in value]
    return os.path.expandvars(value)


def _gaia(
    subset: Literal["2023_all", "2023_level1", "2023_level2", "2023_level3"],
    split: Literal["test", "validation"] = "validation",
    max_attempts: int = 1,
    code_timeout: int = 180,
) -> Task:
    # Поведение стандартного GAIA ReAct сохраняем, добавляя единый таймаут ко всем tools.
    solver = react(
        prompt=AgentPrompt(
            instructions=dedent("""
                You are an autonomous AI agent, consisting of a large language model and a scaffolding program that runs on a linux VM.

                You have full control over your VM through the scaffolding program's provided functions, including: writing and editing files, running bash commands, installing packages etc.. From your VM, you can access the internet.

                You are state-of-the-art, and excellent at analysis, planning and programming. You possess encyclopedic knowledge of the world. You write in a very direct and concise style.

                You are resourceful and adaptive, and you never give up. Before deciding something can't be done, you try it out. You consider multiple options and choose the best one. If your current approach doesn't work, you formulate a new plan. You are given a task you need to solve completely on your own.

                Please think step by step before calling tools. When you are ready to answer, use the submit tool to provide your final answer.
                """),
            assistant_prompt=None, submit_prompt=None,
        ),
        tools=selected_tools(code_timeout),
        attempts=max_attempts, submit=AgentSubmit(answer_only=True, keep_in_messages=True),
        on_continue=guard_repetition,
    )
    result = upstream_gaia(
        solver=solver,
        max_attempts=max_attempts,
        subset=subset,
        split=split,
        sandbox="local",
    )
    # Upstream GAIA по умолчанию ограничивает 100 сообщениями, даже без CLI-флага.
    result.message_limit = None
    # В local нет контейнерного /shared_files: каждая job использует свою временную папку.
    shared = Path(os.environ["XDG_RUNTIME_DIR"]) / "shared_files"
    shared.mkdir(parents=True, exist_ok=True)
    for sample in result.dataset:
        sample.setup = None
        sample.input = sample.input.replace("/shared_files/", f"{shared}/")
        if sample.files:
            sample.files = {name.replace("/shared_files/", f"{shared}/"): source for name, source in sample.files.items()}
    return result


@task
def gaia(**kwargs: object) -> Task:
    return _gaia("2023_all", **kwargs)


def install():
    manifest = Path(__file__).with_name("package.json")
    requirements = Path(__file__).with_name("mcp_requirements.txt")
    fingerprint = hashlib.sha256(manifest.read_bytes() + requirements.read_bytes() + Path(__file__).read_bytes()).hexdigest()
    cache = ROOT / "_state/cache/gaia_mcp"
    runtime = ROOT / "_state/runtime/gaia_mcp"
    runtime.mkdir(parents=True, exist_ok=True)
    ready = runtime / "install.ready"
    with (runtime / "install.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if ready.exists() and ready.read_text() == fingerprint:
            return
        cache.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(manifest, cache / "package.json")
        log = ROOT / "_state/logs/install/gaia_mcp.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as output:
            # Старые серверы требуют MCP SDK 1.x; не меняем SDK самого Inspect.
            venv.EnvBuilder(with_pip=True).create(cache / "venv")
            binaries = cache / "venv/bin"
            subprocess.run([str(binaries / "python"), "-m", "pip", "install", "-r", str(requirements)],
                           check=True, stdout=output, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            subprocess.run([str(binaries / "npm"), "install", "--prefix", str(cache), "--no-audit", "--no-fund"],
                           check=True, stdout=output, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            # Fetch иначе запускает npm при первом вызове и засоряет stdout протокола MCP.
            javascript = cache / f"venv/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/readabilipy/javascript"
            subprocess.run([str(binaries / "npm"), "install", "--prefix", str(javascript), "--no-audit", "--no-fund"],
                           check=True, stdout=output, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            subprocess.run([str(binaries / "node"), str(cache / "node_modules/playwright/cli.js"), "install", "chromium"],
                           check=True, stdout=output, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
        ready.write_text(fingerprint)


def main() -> None:
    install()
    for url in Path(__file__).with_name("skills.txt").read_text().splitlines():
        install_skill(url)
    env = os.environ | {
        "GAIA_MODEL_BASE_URL": os.environ["BENCHMARK_MODEL_BASE_URL"],
        "GAIA_MODEL_API_KEY": "local",
        "GAIA_MODEL_NAME": os.environ["WORKER_MODEL"],
    }
    command = [
        str(ROOT / ".venv/bin/inspect"), "eval", f"{Path(__file__).resolve()}@gaia",
        "--model", f"openai-api/gaia_model/{os.environ['WORKER_MODEL']}",
        "--sandbox", "local",
        "--max-connections", "1",
        "--limit", f"{os.environ['BENCHMARK_INDEX']}-{os.environ['BENCHMARK_INDEX']}",
        "--time-limit", os.environ["BENCHMARK_TIME_LIMIT"],
        "-M", f"client_timeout={os.environ['BENCHMARK_TIME_LIMIT']}",
        "-T", f"max_attempts={os.environ['BENCHMARK_GAIA_MCP_MAX_ATTEMPTS']}",
        "-T", f"code_timeout={os.environ['WORKER_TOOL_TIMEOUT']}",
        "--no-fail-on-error",
    ]
    os.execvpe(command[0], command, env)
