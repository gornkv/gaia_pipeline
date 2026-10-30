"""Бэкенды модели, запускаемые worker через python -m backends.<имя>."""


def error_code(error: dict) -> str | None:
    return {
        "invalid_tool_call": "model:invalid_tool_call",
        "incomplete_tool_call": "model:invalid_tool_call",
        "prefill_memory_aborted": "backend:memory_guard",
        "prefill_memory_exceeded": "backend:memory_guard",
    }.get(error.get("code") or error.get("omlx_code"))
