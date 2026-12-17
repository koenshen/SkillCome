"""Opt-in local traces for SkillCome. Set LLM_TRACE_DIR to a per-run directory."""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

_write_lock = threading.Lock()
_REQUEST_FIELDS = (
    "model", "messages", "max_tokens", "max_completion_tokens", "reasoning_effort",
    "instructions", "input", "max_output_tokens", "reasoning", "tools", "tool_choice",
)


def _serialize(value: Any) -> Any:
    if isinstance(value, SimpleNamespace):
        return vars(value)
    return value.model_dump(exclude_unset=True)


def _answer(response: Any, text: str, *, responses_api: bool) -> dict:
    if responses_api:
        # Responses may expose a summary only. Keep it separate from thinking text.
        answer = {
            "content": text,
            "reasoning_content": getattr(response, "reasoning_content", None),
            "finish_reason": getattr(response, "status", None),
        }
        output = getattr(response, "output", None) or []
        summaries = [part for item in output if getattr(item, "type", None) == "reasoning"
                     for part in (getattr(item, "summary", None) or [])]
        calls = [item for item in output if getattr(item, "type", None) == "function_call"]
        if summaries:
            answer["reasoning_summary"] = summaries
        if calls:
            answer["tool_calls"] = calls
        return answer

    choice = response.choices[0]
    message = choice.message
    thinking = getattr(message, "reasoning_content", None)
    if thinking is None:
        thinking = getattr(message, "reasoning", None)
    answer = {
        "content": message.content,
        "reasoning_content": thinking,
        "finish_reason": getattr(choice, "finish_reason", None),
    }
    for field in ("reasoning_details", "thinking", "tool_calls", "refusal"):
        value = getattr(message, field, None)
        if value is not None:
            answer[field] = value
    return answer


def _append(path: Path, record: dict) -> None:
    line = json.dumps(record, ensure_ascii=False, default=_serialize, separators=(",", ":")) + "\n"
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    with _write_lock:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with os.fdopen(os.open(path, flags, 0o600), "a", encoding="utf-8") as stream:
            stream.write(line)


def record_success(directory: str, role: str, stage: str, request: dict, response: Any, text: str) -> None:
    """Record the actual request and provider usage, without headers or retry diagnostics."""
    try:
        payload = {k: request[k] for k in _REQUEST_FIELDS if k in request}
        if "thinking" in request.get("extra_body", {}):
            payload["thinking"] = request["extra_body"]["thinking"]
        record = {
            "call_id": uuid4().hex,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "method": "SkillCome",
            "model": getattr(response, "model", None) or request["model"],
            "response_id": getattr(response, "id", None),
            "role": role,
            "stage": stage,
            "request": payload,
            "response": _answer(response, text, responses_api="input" in request),
            "usage": getattr(response, "usage", None),
        }
        _append(Path(directory) / f"{role}.jsonl", record)
    except Exception as exc:
        # Do not feed logging failures back into the optimizer or retry loop.
        try:
            logging.getLogger(__name__).warning("LLM trace write failed (%s): %s", role, type(exc).__name__)
        except Exception:
            pass
