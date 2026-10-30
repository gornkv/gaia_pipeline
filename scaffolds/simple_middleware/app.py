"""Минимальный OpenAI-compatible HTTP-прокси для цепочки фич."""

from __future__ import annotations

import importlib
import inspect
import json
import math
import os
import re
import time
import uuid
from typing import Any
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from backends import error_code
from .features import common as h


class ModelClientHTTPError(RuntimeError):
    def __init__(self, status_code: int, detail: str, code: str | None = None) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.code = code


class ModelClient:
    name = "openai_compatible"

    def __init__(self, logs: Path) -> None:
        self.logs = logs
        self.base_url = os.environ["BACKEND_MODEL_BASE_URL"].rstrip("/")
        self.model = os.environ["WORKER_MODEL"]
        self.backend = importlib.import_module(f"backends.{os.environ['WORKER_BACKEND']}")
        self.context_limit = int(os.environ["WORKER_MODEL_CONTEXT_LIMIT"])
        self.avg_tokens_per_second = float(os.environ['SCAFFOLD_AVG_TOKENS_PER_SECOND'])
        if self.context_limit < 1 or not math.isfinite(self.avg_tokens_per_second) or self.avg_tokens_per_second <= 0:
            raise ValueError("model context and average token speed must be positive")
        self.request_timeout = math.ceil(self.context_limit / self.avg_tokens_per_second)
        self.model_stats = {"calls": 0, "max_input_tokens": None, "output_tokens_sum": 0, "time_sum_seconds": 0.0, "usage_complete": True}
        self.usage_calls = 0
        self.avg_token_factor = 1.0

    def save_stats(self) -> None:
        self.model_stats["usage_complete"] = self.usage_calls == self.model_stats["calls"]
        path = self.logs / "scaffold.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"model": self.model_stats, "time_limit_seconds": self.request_timeout, "avg_token_factor": self.avg_token_factor}), encoding="utf-8")
        temporary.replace(path)

    async def health(self) -> None:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(f"{self.base_url}/models", headers={"Authorization": "Bearer local"})
        response.raise_for_status()

    async def chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload = dict(payload, model=self.model, stream=False)
        payload = self.backend.enrich_payload(payload)
        timeout = self.request_timeout
        avg_started = time.monotonic()
        self.model_stats["calls"] += 1
        self.save_stats()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions", headers={"Authorization": "Bearer local"}, json=payload
                )
        except httpx.TimeoutException as error:
            self.save_stats()
            raise ModelClientHTTPError(504, f"Base model request timed out after {timeout:g} seconds") from error
        except httpx.RequestError as error:
            self.save_stats()
            raise ModelClientHTTPError(502, f"Base model connection failed: {error}") from error
        finally:
            self.model_stats["time_sum_seconds"] += time.monotonic() - avg_started
            self.save_stats()

        # Записываем тело до разбора JSON и обработки фичами, без заголовков с секретами.
        with (self.logs / "model-responses.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"timestamp": time.time(), "status": response.status_code,
                                  "request": payload, "response_body": response.text}, ensure_ascii=False) + "\n")
        try:
            result = response.json()
        except ValueError as error:
            if response.is_error:
                raise ModelClientHTTPError(response.status_code, response.text[:4000]) from error
            raise
        if response.is_error or result.get("error"):
            error = result.get("error") or {}
            code = error_code(error)
            detail = error.get("message", response.text)
            match = re.search(r"request \((\d+) tokens\).*context size", detail)
            if match:
                self.model_stats["max_input_tokens"] = max(self.model_stats["max_input_tokens"] or 0, int(match.group(1)))
                self.save_stats()
            # 400 исключает автоматический повтор потенциально уже исполненных tools.
            status = 400 if code else response.status_code if response.is_error else 502
            # Сохраняем код переполнения, иначе Inspect воспринимает его как обычную ошибку запроса.
            context_code = "context_length_exceeded" if error.get("code") == "context_length_exceeded" else None
            raise ModelClientHTTPError(status, f"{code}: {detail[:4000]}" if code else detail[:4000], context_code)
        usage = result.get("usage") or {}
        # Сохраняем пик входного контекста для промежуточного heartbeat job.
        input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
        if isinstance(input_tokens, int):
            self.model_stats["max_input_tokens"] = max(self.model_stats["max_input_tokens"] or 0, input_tokens)
        # completion_tokens уже включает reasoning: отдельно его не прибавляем.
        avg_output_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
        if isinstance(input_tokens, int) and isinstance(avg_output_tokens, int) and avg_output_tokens >= 0:
            self.usage_calls += 1
        if isinstance(avg_output_tokens, int) and avg_output_tokens >= 0:
            self.model_stats["output_tokens_sum"] += avg_output_tokens
        self.save_stats()
        return result


def avg_job_time_limit(handlers: list[Any], context_limit: int) -> int:
    avg_tps = float(os.environ['SCAFFOLD_AVG_TOKENS_PER_SECOND'])
    avg_tool_count = float(os.environ['SCAFFOLD_AVG_TOOL_COUNT'])
    avg_tool_time = float(os.environ['SCAFFOLD_AVG_TOOL_TIME'])
    avg_factors = [float(getattr(handler, "avg_token_factor", lambda: 1)()) for handler in handlers]
    if not all(math.isfinite(value) and value > 0 for value in [avg_tps, *avg_factors]):
        raise ValueError("SCAFFOLD_AVG_TOKENS_PER_SECOND and feature avg_token_factor must be finite and positive")
    if not all(math.isfinite(value) and value >= 0 for value in [avg_tool_count, avg_tool_time]):
        raise ValueError("SCAFFOLD_AVG_TOOL_COUNT and SCAFFOLD_AVG_TOOL_TIME must be finite and nonnegative")
    return math.ceil(context_limit * math.prod(avg_factors) / avg_tps + avg_tool_count * avg_tool_time)


def enabled_features(model_client: ModelClient | None = None) -> list[Any]:
    handlers = []
    for feature in filter(None, os.environ['SCAFFOLD_FEATURES'].split(",")):
        module_name = f"{__package__}.features.{feature}"
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name != module_name:
                raise
            raise ValueError(f"Unknown feature: {feature}") from error
        try:
            feature_class = module.Breakpoints
        except AttributeError as error:
            raise ValueError(f"Feature module {feature} has no Breakpoints class") from error
        if feature_class.feature_name() != feature:
            raise ValueError(f"Feature module {feature} declares name {feature_class.feature_name()}")
        try:
            handlers.append(feature_class(model_client))
        except TypeError:
            handlers.append(feature_class())
    return handlers


class Scaffold:
    def __init__(self, model_client: ModelClient) -> None:
        self.model_client = model_client
        # Runner создаёт отдельный scaffold-процесс на job, поэтому фичи живут до завершения процесса.
        self.features = enabled_features(model_client)
        self.avg_job_time_limit = avg_job_time_limit(self.features, model_client.context_limit)
        model_client.request_timeout = self.avg_job_time_limit
        model_client.avg_token_factor = math.prod(float(getattr(handler, "avg_token_factor", lambda: 1)()) for handler in self.features)
        model_client.save_stats()

    async def _maybe_await(self, result):
        if inspect.isawaitable(result):
            return await result
        return result

    async def chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        task_start = h.is_task_start(payload)
        handlers = self.features

        if h.has_tool_result(payload):
            for middleware in handlers:
                result = middleware.after_tool_call(payload)
                payload = await self._maybe_await(result)

        if task_start:
            for middleware in handlers:
                result = middleware.before_task_call(payload)
                payload = await self._maybe_await(result)
                if payload is None:
                    break

        if payload is not None:
            for middleware in handlers:
                result = middleware.before_chat_message(payload)
                payload = await self._maybe_await(result)
                if payload is None:
                    break

        response = None if payload is None else await self.model_client.chat_completions(payload)

        new_payload = None
        for middleware in handlers:
            result = middleware.after_chat_message(response)
            response, maybe_payload = await self._maybe_await(result)
            if maybe_payload is not None:
                new_payload = maybe_payload

        if response is None or h.is_visible_task_response(response):
            for middleware in handlers:
                result = middleware.after_task_call(response)
                response, maybe_payload = await self._maybe_await(result)
                if maybe_payload is not None:
                    new_payload = maybe_payload

        if new_payload is not None:
            response = await self.chat_completions(new_payload)

        if response is not None and h.has_tool_call(response):
            for middleware in handlers:
                before_tool_call_fn = middleware.before_tool_call
                try:
                    result = before_tool_call_fn(response, payload)
                except TypeError:
                    result = before_tool_call_fn(response)
                result = await self._maybe_await(result)
                if isinstance(result, tuple) and len(result) == 2:
                    response, new_payload = result
                else:
                    response = result
            if new_payload is not None:
                response = await self.chat_completions(new_payload)

        return response



def create_app(logs: Path) -> FastAPI:
    model_client = ModelClient(logs)
    model = model_client.model
    scaffold = Scaffold(model_client)
    app = FastAPI(title="Benchmark Scaffold OpenAI-compatible Proxy")


    @app.get("/health")
    async def health() -> dict[str, Any]:
        await model_client.health()
        return {"ok": True, "adapter": "openai_compatible", "model_client": model_client.name}


    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{
                "id": model,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "scaffold",
            }],
        }


    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        payload = await request.json()
        if payload.get("stream"):
            raise HTTPException(400, "Streaming is not supported")
        try:
            response = await scaffold.chat_completions(payload)
        except ModelClientHTTPError as error:
            return JSONResponse({"error": {"message": error.detail, "type": "model_error", "code": error.code}}, status_code=error.status_code)

        response = dict(response)
        response.update(id=f"scaffold-{uuid.uuid4().hex}", model=model)
        response["scaffold"] = dict(response.get("scaffold") or {})
        response["scaffold"].update(algorithm="features", model_client=model_client.name)
        return JSONResponse(response)
    return app
