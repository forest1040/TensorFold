#!/usr/bin/env python3
"""
OpenAI-Compatible HTTP Server backed by Native SiOQ CUDA/HIP Flint 1.1 Engine (libflint_sioq.so).

Stage 5 upgrades:
  - Native token-by-token SSE streaming (stream=true, stream_options.include_usage, disconnect cancel)
  - enable_thinking=False support (chat_template_kwargs.enable_thinking, request flag, CLI default)
  - Robust <tool_call> XML/JSON -> OpenAI tool_calls parser (prose/fence-safe, multi-call, malformed-safe)
  - KV prefix caching hook/protocol (HIP LCP API, CUDA exact-key API, LRU prefix metadata tracker)
  - Client sampling parameter validation & forwarding + host logits sampler when logits are exposed
  - True concurrent HTTP micro-batching scheduler with cancellation & graceful serialized fallback
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import queue
import random
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

DEFAULT_EOS_TOKEN_IDS: Tuple[int, ...] = (150001, 150003, 150005, 150018)
DEFAULT_MODEL_NAME = "RecursiveSI/flint-v1.1-sioq"

_TOOL_SYSTEM_HEADER = (
    "You are a helpful assistant with access to tools. When a user request requires a tool, "
    "respond ONLY with a tool call in the exact format:\n"
    "<tool_call>function_name<arg_key>param1</arg_key><arg_value>value1</arg_value></tool_call>\n\n"
    "Available tools:\n<tools>\n"
)

_FLINT_XML_TC_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*(<arg_key>[\s\S]*)\Z", re.DOTALL)
_FLINT_XML_NOARGS_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*\Z")
_FLINT_ARG_KV_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)
_FUNC_TAG_RE = re.compile(
    r"^\s*<function\s*=\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*>([\s\S]*?)</function>\s*\Z",
    re.DOTALL,
)
_PARAM_TAG_RE = re.compile(
    r"<parameter\s*=\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*>([\s\S]*?)</parameter>",
    re.DOTALL,
)
_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.DOTALL)
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


class BadRequestError(ValueError):
    """Client input validation error mapped to HTTP 400."""

    def __init__(self, message: str, param: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.param = param


class FlintStats(ctypes.Structure):
    _fields_ = [
        ("load_s", ctypes.c_double),
        ("prefill_s", ctypes.c_double),
        ("decode_s", ctypes.c_double),
        ("prompt_tokens", ctypes.c_uint32),
        ("generated_tokens", ctypes.c_uint32),
        ("verify_rounds", ctypes.c_uint32),
        ("accepted_drafts", ctypes.c_uint32),
        ("kv_bytes_per_seat", ctypes.c_size_t),
        ("swa_kv_bytes_per_seat", ctypes.c_size_t),
        ("full_kv_bytes_per_seat", ctypes.c_size_t),
    ]


@dataclass
class SamplingParams:
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    stop: Tuple[str, ...] = ()
    seed: Optional[int] = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0

    @property
    def is_greedy(self) -> bool:
        return (
            self.temperature == 0.0
            and self.presence_penalty == 0.0
            and self.frequency_penalty == 0.0
            and self.repetition_penalty == 1.0
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "stop": list(self.stop),
            "seed": self.seed,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "repetition_penalty": self.repetition_penalty,
        }


def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise BadRequestError(f"{name} must be a number", param=name)
    f = float(val)
    if not math.isfinite(f):
        raise BadRequestError(f"{name} must be finite", param=name)
    return f


def _as_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise BadRequestError(f"{name} must be an integer", param=name)
    return int(val)


def parse_sampling_params(req: Dict[str, Any], max_ctx: int) -> SamplingParams:
    if "max_completion_tokens" in req and req["max_completion_tokens"] is not None:
        max_tokens = _as_int(req["max_completion_tokens"], "max_completion_tokens")
    elif "max_tokens" in req and req["max_tokens"] is not None:
        max_tokens = _as_int(req["max_tokens"], "max_tokens")
    else:
        max_tokens = 256
    if max_tokens < 1:
        raise BadRequestError("max_tokens must be >= 1", param="max_tokens")
    max_tokens = min(max_tokens, max(1, int(max_ctx)))

    temperature = 0.0
    if req.get("temperature") is not None:
        temperature = _as_finite_float(req["temperature"], "temperature")
        if temperature < 0.0 or temperature > 2.0:
            raise BadRequestError("temperature must be between 0.0 and 2.0", param="temperature")

    top_p = 1.0
    if req.get("top_p") is not None:
        top_p = _as_finite_float(req["top_p"], "top_p")
        if top_p <= 0.0 or top_p > 1.0:
            raise BadRequestError("top_p must be in (0.0, 1.0]", param="top_p")

    top_k = 0
    if req.get("top_k") is not None:
        top_k = _as_int(req["top_k"], "top_k")
        if top_k < 0:
            raise BadRequestError("top_k must be >= 0", param="top_k")
        top_k = min(top_k, 1_000_000)

    min_p = 0.0
    if req.get("min_p") is not None:
        min_p = _as_finite_float(req["min_p"], "min_p")
        if min_p < 0.0 or min_p > 1.0:
            raise BadRequestError("min_p must be in [0.0, 1.0]", param="min_p")

    stop_raw = req.get("stop")
    stop_list: List[str] = []
    if stop_raw is None:
        pass
    elif isinstance(stop_raw, str):
        if stop_raw:
            stop_list.append(stop_raw)
    elif isinstance(stop_raw, list):
        if len(stop_raw) > 16:
            raise BadRequestError("stop supports at most 16 sequences", param="stop")
        for s in stop_raw:
            if not isinstance(s, str):
                raise BadRequestError("stop entries must be strings", param="stop")
            if s:
                stop_list.append(s)
    else:
        raise BadRequestError("stop must be a string or array of strings", param="stop")

    seed: Optional[int] = None
    if req.get("seed") is not None:
        seed = _as_int(req["seed"], "seed")

    presence_penalty = 0.0
    if req.get("presence_penalty") is not None:
        presence_penalty = _as_finite_float(req["presence_penalty"], "presence_penalty")
        if presence_penalty < -2.0 or presence_penalty > 2.0:
            raise BadRequestError("presence_penalty must be in [-2.0, 2.0]", param="presence_penalty")

    frequency_penalty = 0.0
    if req.get("frequency_penalty") is not None:
        frequency_penalty = _as_finite_float(req["frequency_penalty"], "frequency_penalty")
        if frequency_penalty < -2.0 or frequency_penalty > 2.0:
            raise BadRequestError("frequency_penalty must be in [-2.0, 2.0]", param="frequency_penalty")

    repetition_penalty = 1.0
    if req.get("repetition_penalty") is not None:
        repetition_penalty = _as_finite_float(req["repetition_penalty"], "repetition_penalty")
        if repetition_penalty <= 0.0 or repetition_penalty > 4.0:
            raise BadRequestError("repetition_penalty must be in (0.0, 4.0]", param="repetition_penalty")

    return SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        stop=tuple(stop_list),
        seed=seed,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        repetition_penalty=repetition_penalty,
    )


def resolve_enable_thinking(req: Dict[str, Any], default: bool = True) -> bool:
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, dict) and "enable_thinking" in ctk and ctk["enable_thinking"] is not None:
        val = ctk["enable_thinking"]
        if not isinstance(val, bool):
            raise BadRequestError("chat_template_kwargs.enable_thinking must be a boolean", param="chat_template_kwargs.enable_thinking")
        return val
    if "enable_thinking" in req and req["enable_thinking"] is not None:
        val = req["enable_thinking"]
        if not isinstance(val, bool):
            raise BadRequestError("enable_thinking must be a boolean", param="enable_thinking")
        return val
    return bool(default)


def sample_token_from_logits(
    logits: Sequence[float],
    params: SamplingParams,
    token_counts: Optional[Dict[int, int]] = None,
    rng: Optional[random.Random] = None,
) -> int:
    """Host-side token sampler supporting greedy, temperature, top_k, top_p, min_p, penalties, and seed."""
    n = len(logits)
    if n == 0:
        raise ValueError("logits must be non-empty")

    if params.is_greedy:
        best_i = 0
        best_v = logits[0]
        for i in range(1, n):
            v = logits[i]
            if v > best_v:
                best_v = v
                best_i = i
        return best_i

    adjusted = [float(x) for x in logits]
    if token_counts:
        rp = params.repetition_penalty
        pp = params.presence_penalty
        fp = params.frequency_penalty
        for tid, cnt in token_counts.items():
            if 0 <= tid < n and cnt > 0:
                if rp != 1.0:
                    adjusted[tid] = adjusted[tid] / rp if adjusted[tid] > 0.0 else adjusted[tid] * rp
                if pp != 0.0:
                    adjusted[tid] -= pp
                if fp != 0.0:
                    adjusted[tid] -= fp * cnt

    if params.temperature == 0.0:
        best_i = 0
        best_v = adjusted[0]
        for i in range(1, n):
            v = adjusted[i]
            if v > best_v:
                best_v = v
                best_i = i
        return best_i

    inv_t = 1.0 / params.temperature
    scaled = [x * inv_t for x in adjusted]

    candidates = list(range(n))
    if params.top_k > 0 and params.top_k < n:
        candidates.sort(key=lambda idx: scaled[idx], reverse=True)
        candidates = candidates[: params.top_k]

    max_l = max(scaled[i] for i in candidates)
    exps = [(i, math.exp(scaled[i] - max_l)) for i in candidates]
    total = sum(w for _, w in exps)
    if total <= 0.0 or not math.isfinite(total):
        return max(candidates, key=lambda idx: scaled[idx])

    probs = [(i, w / total) for i, w in exps]
    probs.sort(key=lambda pair: pair[1], reverse=True)

    if params.min_p > 0.0 and probs:
        thresh = probs[0][1] * params.min_p
        filtered = [p for p in probs if p[1] >= thresh]
        if filtered:
            probs = filtered

    if params.top_p < 1.0 and probs:
        kept: List[Tuple[int, float]] = []
        cum = 0.0
        for i, p in probs:
            kept.append((i, p))
            cum += p
            if cum >= params.top_p:
                break
        probs = kept

    norm = sum(p for _, p in probs)
    if norm <= 0.0:
        return probs[0][0]
    r = (rng.random() if rng is not None else random.random()) * norm
    acc = 0.0
    for i, p in probs:
        acc += p
        if r <= acc:
            return i
    return probs[-1][0]


def _build_tool_schemas(tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    schemas: Dict[str, Dict[str, Any]] = {}
    if not tools or not isinstance(tools, list):
        return schemas
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if t.get("type") == "function" and isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if isinstance(name, str) and name:
            params = fn.get("parameters")
            props = params.get("properties") if isinstance(params, dict) and isinstance(params.get("properties"), dict) else {}
            schemas[name] = props
    return schemas


def _coerce_arg_value(raw: str, schema: Optional[Dict[str, Any]]) -> Any:
    s = raw.strip()
    expected_type = schema.get("type") if isinstance(schema, dict) else None
    if isinstance(expected_type, list):
        non_null = [t for t in expected_type if t != "null"]
        expected_type = non_null[0] if len(non_null) == 1 else None

    if expected_type == "string":
        return s
    if expected_type == "integer":
        try:
            return int(s)
        except ValueError:
            return s
    if expected_type == "number":
        try:
            val = float(s)
            return int(val) if val.is_integer() and "." not in s and "e" not in s.lower() else val
        except ValueError:
            return s
    if expected_type == "boolean":
        low = s.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return s
    if expected_type in ("object", "array"):
        try:
            parsed = json.loads(s)
            if (expected_type == "object" and isinstance(parsed, dict)) or (
                expected_type == "array" and isinstance(parsed, list)
            ):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass
        return s

    if not s:
        return ""
    if s in ("true", "false", "null") or (s[0] in "{[\"" and s[-1] in "}]\"") or _looks_like_json_number(s):
        try:
            return json.loads(s)
        except (json.JSONDecodeError, ValueError):
            return s
    return s


def _looks_like_json_number(s: str) -> bool:
    return bool(re.match(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z", s))


def _make_openai_tool_call(name: str, args: Dict[str, Any], call_id: Optional[str] = None) -> Dict[str, Any]:
    cid = call_id if isinstance(call_id, str) and call_id else f"call_{uuid.uuid4().hex[:24]}"
    return {
        "id": cid,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False),
        },
    }


def _parse_tool_call_body(body: str, tool_schemas: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    stripped = body.strip()
    if not stripped:
        return None

    # Variant 1: JSON body {"name": ..., "arguments": {...}|"..."}
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(obj, dict):
            return None
        name = obj.get("name")
        if not isinstance(name, str) or not name.strip():
            return None
        raw_args = obj.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except (json.JSONDecodeError, ValueError):
                return None
        if not isinstance(raw_args, dict):
            return None
        return _make_openai_tool_call(name.strip(), raw_args, call_id=obj.get("id"))

    # Variant 2: XML <function=name><parameter=k>v</parameter></function>
    fm = _FUNC_TAG_RE.match(stripped)
    if fm:
        fn_name = fm.group(1).strip()
        inner = fm.group(2)
        schema = tool_schemas.get(fn_name, {})
        args: Dict[str, Any] = {}
        last_end = 0
        for pm in _PARAM_TAG_RE.finditer(inner):
            if inner[last_end : pm.start()].strip():
                return None
            k = pm.group(1).strip()
            v = pm.group(2)
            args[k] = _coerce_arg_value(v, schema.get(k))
            last_end = pm.end()
        if inner[last_end:].strip():
            return None
        return _make_openai_tool_call(fn_name, args)

    # Variant 3: Flint native XML <tool_call>fn_name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>
    xm = _FLINT_XML_TC_RE.match(stripped)
    if xm:
        fn_name = xm.group(1).strip()
        kv_body = xm.group(2)
        schema = tool_schemas.get(fn_name, {})
        args = {}
        last_end = 0
        found = 0
        for kvm in _FLINT_ARG_KV_RE.finditer(kv_body):
            if kv_body[last_end : kvm.start()].strip():
                return None
            k = kvm.group(1).strip()
            if not k:
                return None
            v = kvm.group(2)
            args[k] = _coerce_arg_value(v, schema.get(k))
            last_end = kvm.end()
            found += 1
        if found == 0 or kv_body[last_end:].strip():
            return None
        return _make_openai_tool_call(fn_name, args)

    # Variant 4: Flint no-arg function call <tool_call>fn_name</tool_call>
    nm = _FLINT_XML_NOARGS_RE.match(stripped)
    if nm:
        fn_name = nm.group(1).strip()
        # Only treat bare identifier as a no-arg tool call when declared in tools schema
        # (prevents turning prose like <tool_call>syntax</tool_call> into a bogus tool call).
        if fn_name in tool_schemas:
            return _make_openai_tool_call(fn_name, {})

    return None


def _is_prose_quoted_open(text: str, pos: int) -> bool:
    """Reject `<tool_call>` when immediately wrapped in prose quote chars like `"<tool_call>"`."""
    if pos > 0 and text[pos - 1] in ('"', "'"):
        after = pos + len(_TOOL_OPEN)
        if after < len(text) and text[after] in ('"', "'"):
            return True
    return False


def parse_tool_calls(
    text: str,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Parse one or more `<tool_call>...</tool_call>` blocks into OpenAI `tool_calls`.

    Leaves `<tool_call>` untouched inside:
      - fenced code blocks (```...``` or ~~~...~~~)
      - inline code spans (`...`)
      - prose-quoted mentions (e.g. `"<tool_call>"` or unclosed tags)
      - malformed JSON / invalid XML bodies
    """
    if _TOOL_OPEN not in text:
        return text, []

    tool_schemas = _build_tool_schemas(tools)
    out_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []

    i = 0
    n = len(text)
    in_fence: Optional[str] = None
    inline_ticks = 0

    while i < n:
        ch = text[i]

        # Track fenced code blocks at start of line
        if inline_ticks == 0 and (i == 0 or text[i - 1] == "\n"):
            if text.startswith("```", i) or text.startswith("~~~", i):
                marker = text[i : i + 3]
                if in_fence is None:
                    in_fence = marker
                elif in_fence == marker:
                    in_fence = None
                out_parts.append(marker)
                i += 3
                continue

        # Track inline code spans outside fenced blocks
        if in_fence is None and ch == "`":
            j = i
            while j < n and text[j] == "`":
                j += 1
            tick_len = j - i
            if inline_ticks == 0:
                inline_ticks = tick_len
            elif inline_ticks == tick_len:
                inline_ticks = 0
            out_parts.append(text[i:j])
            i = j
            continue

        if in_fence is None and inline_ticks == 0 and text.startswith(_TOOL_OPEN, i):
            if not _is_prose_quoted_open(text, i):
                close_idx = text.find(_TOOL_CLOSE, i + len(_TOOL_OPEN))
                if close_idx != -1:
                    inner = text[i + len(_TOOL_OPEN) : close_idx]
                    parsed = _parse_tool_call_body(inner, tool_schemas)
                    if parsed is not None:
                        tool_calls.append(parsed)
                        i = close_idx + len(_TOOL_CLOSE)
                        continue

        out_parts.append(ch)
        i += 1

    cleaned = "".join(out_parts)
    if tool_calls:
        cleaned = cleaned.strip()
    return cleaned, tool_calls


def split_thinking_and_content(
    text: str,
    enable_thinking: bool = True,
    prompt_opened_think: bool = False,
) -> Tuple[Optional[str], str]:
    """
    Separate `<think>...</think>` reasoning from assistant content.

    When `enable_thinking` is False, any emitted `<think>...</think>` blocks
    (or unclosed `<think>` tail) are cleanly stripped and reasoning is None.
    When `enable_thinking` is True and `prompt_opened_think` is True, an
    unmatched leading `</think>` closes the implicit prompt `<think>` block.
    """
    if not text:
        return None, ""

    reasoning_parts: List[str] = []
    working = text

    if (prompt_opened_think or not enable_thinking) and _THINK_CLOSE in working:
        first_close = working.find(_THINK_CLOSE)
        first_open = working.find(_THINK_OPEN)
        if first_open == -1 or first_close < first_open:
            head = working[:first_close].strip()
            if head:
                reasoning_parts.append(head)
            working = working[first_close + len(_THINK_CLOSE) :]

    def _collect(match: re.Match) -> str:
        inner = match.group(1).strip()
        if inner:
            reasoning_parts.append(inner)
        return ""

    working = _THINK_BLOCK_RE.sub(_collect, working)

    # Handle unclosed `<think>` (e.g. truncated by max_tokens)
    if _THINK_OPEN in working:
        open_idx = working.find(_THINK_OPEN)
        tail = working[open_idx + len(_THINK_OPEN) :].strip()
        if tail:
            reasoning_parts.append(tail)
        working = working[:open_idx]
    elif prompt_opened_think and not reasoning_parts:
        # Entire generation stayed inside the prompt-opened `<think>` block
        tail = working.strip()
        if tail:
            reasoning_parts.append(tail)
        working = ""

    content = working.strip() if reasoning_parts else working
    if not enable_thinking:
        return None, content.lstrip() if reasoning_parts else content
    reasoning = "\n".join(reasoning_parts) if reasoning_parts else None
    return reasoning, content


def find_stop_sequence(text: str, stop_seqs: Sequence[str]) -> Tuple[int, Optional[str]]:
    """Return earliest index and matched stop string, or (-1, None)."""
    best_idx = -1
    best_stop: Optional[str] = None
    for s in stop_seqs:
        if not s:
            continue
        idx = text.find(s)
        if idx != -1 and (best_idx == -1 or idx < best_idx):
            best_idx = idx
            best_stop = s
    return best_idx, best_stop


def _format_assistant_tool_calls(tool_calls: Any) -> str:
    if not isinstance(tool_calls, list):
        return ""
    parts: List[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = fn.get("name", "")
        if not name:
            continue
        args_raw = fn.get("arguments", "{}")
        if isinstance(args_raw, str):
            try:
                args = json.loads(args_raw) if args_raw.strip() else {}
            except (json.JSONDecodeError, ValueError):
                args = {}
        elif isinstance(args_raw, dict):
            args = args_raw
        else:
            args = {}
        kv = "".join(
            f"<arg_key>{k}</arg_key><arg_value>{json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}</arg_value>"
            for k, v in args.items()
        )
        parts.append(f"<tool_call>{name}{kv}</tool_call>")
    return "".join(parts)


def format_flint_chat(
    messages: List[dict],
    tools: Optional[List[Dict[str, Any]]] = None,
    enable_thinking: bool = True,
) -> Tuple[str, bool]:
    """
    Format OpenAI chat messages matching Flint-1.1 official chat_template.jinja.
    Returns `(prompt_text, prompt_opened_think)`.
    """
    parts: List[str] = []
    tools_pending = bool(tools and isinstance(tools, list))
    tool_preamble = ""
    if tools_pending:
        tool_preamble = (
            "<|system|>\n# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            + "\n".join(json.dumps(t.get("function", t) if isinstance(t, dict) else t, ensure_ascii=False) for t in tools)
            + "\n</tools>\n\n"
            "For each function call, output the function name and arguments within the following XML format:\n"
            "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n"
        )

    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if content is None:
            content = ""
        elif isinstance(content, list):
            content = "".join(
                p.get("text", "") if isinstance(p, dict) and p.get("type") == "text" else str(p)
                for p in content
            )
        if tools_pending and role != "system":
            parts.append(tool_preamble)
            tools_pending = False
        if role == "system":
            parts.append(f"<|system|>{content}")
            if tools_pending:
                parts.append(tool_preamble)
                tools_pending = False
        elif role == "developer":
            parts.append(f"<|developer|>{content}")
        elif role == "user":
            parts.append(f"<|user|>{content}")
        elif role == "assistant":
            rc = m.get("reasoning_content") or ""
            tc_xml = _format_assistant_tool_calls(m.get("tool_calls"))
            think_part = f"<think>{rc}</think>" if rc else ""
            parts.append(f"<|assistant|>{think_part}{content}{tc_xml}")
        elif role == "tool":
            parts.append(f"<|observation|><tool_response>{content}</tool_response>")

    if tools_pending:
        parts.append(tool_preamble)

    if enable_thinking:
        parts.append("<|assistant|>")
    else:
        parts.append("<|assistant|><think>\n</think>\n")
    return "".join(parts), False

@dataclass
class PrefixCacheLookup:
    cache_key: str
    matched_tokens: int = 0
    reused_tokens: int = 0
    matched_entry_id: Optional[str] = None
    kv_path: Optional[str] = None
    hit: bool = False


class KVPrefixCache:
    """
    Thread-safe LRU prompt prefix cache tracker and backend hook coordinator.

    Tracks longest shared token prefixes across requests and exposes a clean
    key/metadata protocol for backends that support `.sioq-kv` LCP or exact-key reuse.
    """

    def __init__(self, max_entries: int = 256, min_prefix_tokens: int = 32, cache_dir: Optional[str] = None):
        self.max_entries = max(1, int(max_entries))
        self.min_prefix_tokens = max(1, int(min_prefix_tokens))
        self.cache_dir = cache_dir
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, Tuple[Tuple[int, ...], Optional[str], float]]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.matched_tokens_total = 0
        self.reused_tokens_total = 0

    @staticmethod
    def compute_key(
        token_ids: Sequence[int],
        namespace: str = "",
        extra_key: Optional[str] = None,
    ) -> str:
        h = hashlib.blake2b(digest_size=16)
        if namespace:
            h.update(namespace.encode("utf-8"))
            h.update(b"\x00")
        if extra_key:
            h.update(extra_key.encode("utf-8"))
            h.update(b"\x00")
        for tid in token_ids:
            h.update(int(tid).to_bytes(4, "little", signed=False))
        return h.hexdigest()

    @staticmethod
    def _lcp_len(a: Sequence[int], b: Sequence[int]) -> int:
        lim = min(len(a), len(b))
        i = 0
        while i < lim and a[i] == b[i]:
            i += 1
        return i

    def lookup(
        self,
        token_ids: Sequence[int],
        namespace: str = "",
        extra_key: Optional[str] = None,
    ) -> PrefixCacheLookup:
        cache_key = self.compute_key(token_ids, namespace=namespace, extra_key=extra_key)
        ns_prefix = f"{namespace}|{extra_key or ''}|"
        best_len = 0
        best_id: Optional[str] = None
        best_path: Optional[str] = None

        with self._lock:
            for eid, (stored_toks, kv_path, _ts) in reversed(self._entries.items()):
                if not eid.startswith(ns_prefix):
                    continue
                lcp = self._lcp_len(token_ids, stored_toks)
                if lcp > best_len:
                    best_len = lcp
                    best_id = eid
                    best_path = kv_path
                    if best_len == len(token_ids):
                        break
            if best_len >= self.min_prefix_tokens and best_id is not None:
                self._entries.move_to_end(best_id)
                self.hits += 1
                self.matched_tokens_total += best_len
                return PrefixCacheLookup(
                    cache_key=cache_key,
                    matched_tokens=best_len,
                    reused_tokens=0,
                    matched_entry_id=best_id,
                    kv_path=best_path,
                    hit=True,
                )
            self.misses += 1
            return PrefixCacheLookup(cache_key=cache_key)

    def record(
        self,
        token_ids: Sequence[int],
        namespace: str = "",
        extra_key: Optional[str] = None,
        kv_path: Optional[str] = None,
        reused_tokens: int = 0,
    ) -> str:
        cache_key = self.compute_key(token_ids, namespace=namespace, extra_key=extra_key)
        eid = f"{namespace}|{extra_key or ''}|{cache_key}"
        with self._lock:
            if reused_tokens > 0:
                self.reused_tokens_total += int(reused_tokens)
            self._entries[eid] = (tuple(int(t) for t in token_ids), kv_path, time.monotonic())
            self._entries.move_to_end(eid)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        return cache_key

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "hits": self.hits,
                "misses": self.misses,
                "matched_tokens_total": self.matched_tokens_total,
                "reused_tokens_total": self.reused_tokens_total,
                "min_prefix_tokens": self.min_prefix_tokens,
                "cache_dir": self.cache_dir,
            }


@dataclass
class GenerationResult:
    text: str
    out_ids: List[int]
    stats: FlintStats
    cached_tokens: int = 0
    matched_prefix_tokens: int = 0
    prefix_cache_key: str = ""
    finish_reason: Optional[str] = None
    cancelled: bool = False


@dataclass
class _StreamEvent:
    kind: str  # "token" | "done" | "error"
    token_id: Optional[int] = None
    text_delta: Optional[str] = None
    result: Optional[GenerationResult] = None
    error: Optional[BaseException] = None


@dataclass
class _ScheduledRequest:
    prompt_ids: List[int]
    sampling: SamplingParams
    draft: Optional[bool]
    prefix_lookup: PrefixCacheLookup
    prefix_namespace: str
    prompt_cache_key: Optional[str]
    stream: bool
    cancel_event: threading.Event
    events: "queue.Queue[_StreamEvent]" = field(default_factory=queue.Queue)
    enqueued_at: float = field(default_factory=time.monotonic)


class _CTypesFlintBackend:
    """Thin wrapper around libflint_sioq.so (CUDA or HIP) with capability probing."""

    def __init__(
        self,
        lib_path: str,
        model_dir: str,
        dflash_dir: Optional[str],
        max_ctx: int,
        max_seats: int,
        use_graphs: int,
        tp_size: int,
        kv_cache_dir: Optional[str],
        vocab_size: Optional[int],
    ):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.flint_engine_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ]
        self.lib.flint_engine_create.restype = ctypes.c_void_p
        if hasattr(self.lib, "flint_engine_create_tp"):
            self.lib.flint_engine_create_tp.argtypes = [
                ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32,
            ]
            self.lib.flint_engine_create_tp.restype = ctypes.c_void_p
        self.lib.flint_engine_destroy.argtypes = [ctypes.c_void_p]
        self.lib.flint_engine_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(FlintStats)]
        if hasattr(self.lib, "flint_engine_reset_seat"):
            self.lib.flint_engine_reset_seat.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if hasattr(self.lib, "flint_engine_set_verify_m"):
            self.lib.flint_engine_set_verify_m.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if hasattr(self.lib, "flint_engine_prefill"):
            self.lib.flint_engine_prefill.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
            ]
            self.lib.flint_engine_prefill.restype = ctypes.c_int
        if hasattr(self.lib, "flint_engine_step_greedy"):
            self.lib.flint_engine_step_greedy.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float),
            ]
            self.lib.flint_engine_step_greedy.restype = ctypes.c_int
        self.lib.flint_engine_generate_plain.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(FlintStats),
        ]
        self.lib.flint_engine_generate_plain.restype = ctypes.c_int
        self.lib.flint_engine_generate_dflash.argtypes = self.lib.flint_engine_generate_plain.argtypes
        self.lib.flint_engine_generate_dflash.restype = ctypes.c_int
        if hasattr(self.lib, "flint_engine_generate_concurrent"):
            self.lib.flint_engine_generate_concurrent.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)), ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32, ctypes.c_int,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)), ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(FlintStats),
            ]
            self.lib.flint_engine_generate_concurrent.restype = ctypes.c_int

        # KV cache API differs between HIP (LCP + abi_hash) and CUDA (exact prefix tokens).
        self.has_hip_kv_lcp = all(
            hasattr(self.lib, sym)
            for sym in (
                "flint_engine_kv_abi_hash",
                "flint_engine_kv_find_best_lcp",
                "flint_engine_prefill_lcp",
            )
        )
        if self.has_hip_kv_lcp:
            self.lib.flint_engine_kv_abi_hash.argtypes = [ctypes.c_void_p]
            self.lib.flint_engine_kv_abi_hash.restype = ctypes.c_uint64
            self.lib.flint_engine_kv_find_best_lcp.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32,
                ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32),
            ]
            self.lib.flint_engine_kv_find_best_lcp.restype = ctypes.c_int
            self.lib.flint_engine_prefill_lcp.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint64,
                ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ]
            self.lib.flint_engine_prefill_lcp.restype = ctypes.c_int
            if hasattr(self.lib, "flint_engine_kv_save_tokens"):
                self.lib.flint_engine_kv_save_tokens.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint64,
                ]
                self.lib.flint_engine_kv_save_tokens.restype = ctypes.c_int
        self.has_cuda_kv_exact = (
            not self.has_hip_kv_lcp
            and hasattr(self.lib, "flint_engine_kv_save")
            and hasattr(self.lib, "flint_engine_kv_load")
        )
        if self.has_cuda_kv_exact:
            self.lib.flint_engine_kv_save.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
                ctypes.c_uint32, ctypes.c_char_p, ctypes.POINTER(ctypes.c_double),
            ]
            self.lib.flint_engine_kv_save.restype = ctypes.c_int
            self.lib.flint_engine_kv_load.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
                ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double),
            ]
            self.lib.flint_engine_kv_load.restype = ctypes.c_int

        self.use_dflash = bool(dflash_dir)
        self.tp_size = int(tp_size)
        self.max_seats = int(max_seats)
        self.kv_cache_dir = kv_cache_dir
        self.vocab_size = vocab_size
        self.engine_name = "flint_sioq_hip" if self.has_hip_kv_lcp else "flint_sioq_cuda"
        self.supports_streaming = bool(
            hasattr(self.lib, "flint_engine_prefill")
            and hasattr(self.lib, "flint_engine_step_greedy")
            and self.vocab_size
            and self.vocab_size > 0
        )
        self.supports_batching = hasattr(self.lib, "flint_engine_generate_concurrent") and self.max_seats > 1

        if hasattr(self.lib, "flint_engine_create_tp"):
            self.eng = self.lib.flint_engine_create_tp(
                model_dir.encode("utf-8"),
                dflash_dir.encode("utf-8") if dflash_dir else None,
                max_ctx, max_seats, use_graphs, self.tp_size,
            )
        else:
            if self.tp_size > 1:
                os.environ["FLINT_TP"] = str(self.tp_size)
            self.eng = self.lib.flint_engine_create(
                model_dir.encode("utf-8"),
                dflash_dir.encode("utf-8") if dflash_dir else None,
                max_ctx, max_seats, use_graphs,
            )
        if not self.eng:
            raise RuntimeError("flint_engine_create failed")

        self.info = FlintStats()
        self.lib.flint_engine_get_info(self.eng, ctypes.byref(self.info))
        self.tokenizer_hash = self._compute_tokenizer_hash(model_dir)
        self.kv_abi_hash = int(self.lib.flint_engine_kv_abi_hash(self.eng)) if self.has_hip_kv_lcp else 0

    @staticmethod
    def _compute_tokenizer_hash(model_dir: str) -> int:
        tok_path = Path(model_dir) / "tokenizer.json"
        if not tok_path.exists():
            return 0
        digest = hashlib.sha256(tok_path.read_bytes()).digest()
        return int.from_bytes(digest[:8], "little", signed=False)

    def warm_graphs(self, warm_ids: List[int]) -> None:
        in_arr = (ctypes.c_uint32 * len(warm_ids))(*warm_ids)
        out_arr = (ctypes.c_uint32 * 8)()
        st = FlintStats()
        self.lib.flint_engine_generate_plain(self.eng, 0, in_arr, len(warm_ids), 4, 1, out_arr, ctypes.byref(st))
        if self.use_dflash and hasattr(self.lib, "flint_engine_set_verify_m"):
            for vm in (3, 4, 5, 6, 7, 8):
                self.lib.flint_engine_set_verify_m(self.eng, vm)
                self.lib.flint_engine_generate_dflash(self.eng, 0, in_arr, len(warm_ids), 8, 1, out_arr, ctypes.byref(st))
            self.lib.flint_engine_set_verify_m(self.eng, 0)

    def generate(
        self,
        prompt_ids: List[int],
        sampling: SamplingParams,
        draft: Optional[bool] = None,
        prefix_lookup: Optional[PrefixCacheLookup] = None,
        eos_token_ids: Tuple[int, ...] = DEFAULT_EOS_TOKEN_IDS,
    ) -> Tuple[List[int], FlintStats, int]:
        n_prompt = len(prompt_ids)
        max_tokens = sampling.max_tokens
        in_arr = (ctypes.c_uint32 * n_prompt)(*prompt_ids)
        out_arr = (ctypes.c_uint32 * max_tokens)()
        st = FlintStats()
        use_df = self.use_dflash if draft is None else (draft and self.use_dflash)

        # If non-greedy sampling is requested and logits are available, route through token step loop.
        if not sampling.is_greedy and self.supports_streaming:
            out_ids, st, cached = self.generate_stream(
                prompt_ids, sampling, draft=draft, prefix_lookup=prefix_lookup,
                eos_token_ids=eos_token_ids, on_token=None, cancel_event=None,
            )
            return out_ids, st, cached

        fn = self.lib.flint_engine_generate_dflash if use_df else self.lib.flint_engine_generate_plain
        n_gen = fn(self.eng, 0, in_arr, n_prompt, max_tokens, 1, out_arr, ctypes.byref(st))
        if n_gen < 0:
            raise RuntimeError("generation failed")
        return [int(out_arr[i]) for i in range(n_gen)], st, 0

    def _prefill_with_optional_lcp(
        self,
        seat: int,
        in_arr: ctypes.Array,
        n_prompt: int,
        logits_buf: ctypes.Array,
        min_lcp: int = 32,
    ) -> Tuple[int, Optional[int]]:
        """
        Prefill `seat` using HIP LCP or CUDA exact-key KV cache when available.
        Returns `(cached_tokens, optional_exact_next_tok)`.
        """
        if self.kv_cache_dir and os.path.isdir(self.kv_cache_dir) and n_prompt > 1:
            if self.has_hip_kv_lcp:
                best_path = ctypes.create_string_buffer(1024)
                lcp_len = ctypes.c_uint32(0)
                rc = self.lib.flint_engine_kv_find_best_lcp(
                    self.eng,
                    self.kv_cache_dir.encode("utf-8"),
                    in_arr,
                    n_prompt,
                    self.tokenizer_hash,
                    min_lcp,
                    best_path,
                    ctypes.sizeof(best_path),
                    ctypes.byref(lcp_len),
                )
                if rc == 0 and best_path.value:
                    used_lcp = ctypes.c_uint32(0)
                    swa_rep = ctypes.c_uint32(0)
                    prc = self.lib.flint_engine_prefill_lcp(
                        self.eng, seat, best_path.value, in_arr, n_prompt,
                        self.tokenizer_hash, min_lcp, 0, logits_buf,
                        ctypes.byref(used_lcp), ctypes.byref(swa_rep),
                    )
                    if prc == 0:
                        return int(used_lcp.value), None
            elif self.has_cuda_kv_exact:
                last_next = ctypes.c_uint32(0)
                load_ms = ctypes.c_double(0.0)
                lrc = self.lib.flint_engine_kv_load(
                    self.eng, seat, in_arr, n_prompt,
                    self.kv_cache_dir.encode("utf-8"),
                    ctypes.byref(last_next), ctypes.byref(load_ms),
                )
                if lrc == 0:
                    return int(n_prompt), int(last_next.value)

        if hasattr(self.lib, "flint_engine_reset_seat"):
            self.lib.flint_engine_reset_seat(self.eng, seat)
        if self.lib.flint_engine_prefill(self.eng, seat, in_arr, n_prompt, 0, logits_buf) != 0:
            raise RuntimeError("prefill failed")
        return 0, None

    def generate_stream(
        self,
        prompt_ids: List[int],
        sampling: SamplingParams,
        draft: Optional[bool] = None,
        prefix_lookup: Optional[PrefixCacheLookup] = None,
        eos_token_ids: Tuple[int, ...] = DEFAULT_EOS_TOKEN_IDS,
        on_token: Optional[Callable[[int], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[List[int], FlintStats, int]:
        if not self.supports_streaming:
            out_ids, st, cached = self.generate(
                prompt_ids, sampling, draft=draft, prefix_lookup=prefix_lookup, eos_token_ids=eos_token_ids,
            )
            if on_token is not None:
                for tid in out_ids:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    on_token(tid)
            return out_ids, st, cached

        n_prompt = len(prompt_ids)
        in_arr = (ctypes.c_uint32 * n_prompt)(*prompt_ids)
        logits_buf = (ctypes.c_float * int(self.vocab_size))()
        rng = random.Random(sampling.seed) if sampling.seed is not None else random.Random()
        token_counts: Dict[int, int] = {}
        eos_set = set(eos_token_ids)
        want_logits_each_step = not sampling.is_greedy

        t0 = time.monotonic()
        cached_tokens, exact_first_tok = self._prefill_with_optional_lcp(0, in_arr, n_prompt, logits_buf)
        t1 = time.monotonic()

        out_ids: List[int] = []
        if exact_first_tok is not None and sampling.is_greedy:
            next_tok = exact_first_tok
        else:
            next_tok = sample_token_from_logits(logits_buf, sampling, token_counts, rng)
        out_ids.append(next_tok)
        token_counts[next_tok] = token_counts.get(next_tok, 0) + 1
        if on_token is not None:
            on_token(next_tok)

        t2 = time.monotonic()
        nxt_c = ctypes.c_uint32(0)
        while len(out_ids) < sampling.max_tokens:
            if cancel_event is not None and cancel_event.is_set():
                break
            if next_tok in eos_set:
                break
            step_logits = logits_buf if want_logits_each_step else None
            rc = self.lib.flint_engine_step_greedy(self.eng, 0, next_tok, 0, ctypes.byref(nxt_c), step_logits)
            if rc != 0:
                raise RuntimeError("step_greedy failed")
            if want_logits_each_step:
                next_tok = sample_token_from_logits(logits_buf, sampling, token_counts, rng)
            else:
                next_tok = int(nxt_c.value)
            out_ids.append(next_tok)
            token_counts[next_tok] = token_counts.get(next_tok, 0) + 1
            if on_token is not None:
                on_token(next_tok)
        t3 = time.monotonic()

        st = FlintStats()
        self.lib.flint_engine_get_info(self.eng, ctypes.byref(st))
        st.prefill_s = t1 - t0
        st.decode_s = t3 - t2
        st.prompt_tokens = n_prompt
        st.generated_tokens = len(out_ids)
        st.verify_rounds = 0
        st.accepted_drafts = 0
        return out_ids, st, cached_tokens

    def generate_batch(
        self,
        reqs: List[_ScheduledRequest],
        eos_token_ids: Tuple[int, ...] = DEFAULT_EOS_TOKEN_IDS,
    ) -> List[Tuple[List[int], FlintStats, int]]:
        n_seats = len(reqs)
        if not self.supports_batching or n_seats <= 1:
            return [
                self.generate(
                    r.prompt_ids, r.sampling, draft=r.draft,
                    prefix_lookup=r.prefix_lookup, eos_token_ids=eos_token_ids,
                )
                for r in reqs
            ]

        max_new = max(r.sampling.max_tokens for r in reqs)
        p_arrs = [(ctypes.c_uint32 * len(r.prompt_ids))(*r.prompt_ids) for r in reqs]
        p_ptrs = (ctypes.POINTER(ctypes.c_uint32) * n_seats)(*[ctypes.cast(a, ctypes.POINTER(ctypes.c_uint32)) for a in p_arrs])
        p_lens = (ctypes.c_uint32 * n_seats)(*[len(r.prompt_ids) for r in reqs])
        o_arrs = [(ctypes.c_uint32 * max_new)() for _ in reqs]
        o_ptrs = (ctypes.POINTER(ctypes.c_uint32) * n_seats)(*[ctypes.cast(a, ctypes.POINTER(ctypes.c_uint32)) for a in o_arrs])
        o_lens = (ctypes.c_uint32 * n_seats)()
        st_all = FlintStats()
        rc = self.lib.flint_engine_generate_concurrent(
            self.eng, n_seats, p_ptrs, p_lens, max_new, 1, o_ptrs, o_lens, ctypes.byref(st_all),
        )
        if rc < 0:
            raise RuntimeError("concurrent batch generation failed")
        results: List[Tuple[List[int], FlintStats, int]] = []
        for idx, r in enumerate(reqs):
            limit = min(int(o_lens[idx]), r.sampling.max_tokens)
            ids = [int(o_arrs[idx][j]) for j in range(limit)]
            st = FlintStats()
            st.load_s = st_all.load_s
            st.prefill_s = st_all.prefill_s
            st.decode_s = st_all.decode_s
            st.prompt_tokens = len(r.prompt_ids)
            st.generated_tokens = len(ids)
            st.verify_rounds = 0
            st.accepted_drafts = 0
            results.append((ids, st, 0))
        return results

    def close(self) -> None:
        if self.eng:
            self.lib.flint_engine_destroy(self.eng)
            self.eng = None


def _load_vocab_size(model_dir: str, tok: Any) -> Optional[int]:
    for fname in ("config.json", "sioq_manifest.json"):
        p = Path(model_dir) / fname
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                for key in ("vocab_size", "vocab"):
                    val = data.get(key)
                    if isinstance(val, int) and val > 0:
                        return val
            except Exception:
                pass
    if tok is not None and hasattr(tok, "get_vocab_size"):
        try:
            vs = int(tok.get_vocab_size())
            if vs > 0:
                return vs
        except Exception:
            pass
    return None


class FlintRuntime:
    def __init__(
        self,
        lib_path: Optional[str] = None,
        model_dir: Optional[str] = None,
        dflash_dir: Optional[str] = None,
        max_ctx: int = 32768,
        max_seats: int = 4,
        use_graphs: int = 1,
        kv_cache_dir: Optional[str] = None,
        tp_size: int = 1,
        *,
        disable_thinking: bool = False,
        max_batch_size: Optional[int] = None,
        batch_wait_ms: float = 4.0,
        kv_prefix_min_tokens: int = 32,
        eos_token_ids: Sequence[int] = DEFAULT_EOS_TOKEN_IDS,
        backend: Any = None,
        tokenizer: Any = None,
    ):
        self.max_ctx = int(max_ctx)
        self.max_seats = max(1, int(max_seats))
        self.tp_size = int(tp_size)
        self.default_enable_thinking = not bool(disable_thinking)
        self.max_batch_size = max(1, int(max_batch_size if max_batch_size is not None else self.max_seats))
        self.batch_wait_s = max(0.0, float(batch_wait_ms) / 1000.0)
        self.eos_token_ids = tuple(int(t) for t in eos_token_ids)
        self.eos_set = set(self.eos_token_ids)
        self.kv_cache_dir = kv_cache_dir or os.environ.get("FLINT_KV_CACHE_DIR") or None

        if tokenizer is not None:
            self.tok = tokenizer
        else:
            if not model_dir:
                raise ValueError("model_dir is required when tokenizer is not provided")
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))

        if backend is not None:
            self.backend = backend
            self.use_dflash = bool(getattr(backend, "use_dflash", bool(dflash_dir)))
            self.info = getattr(backend, "info", FlintStats())
            self.engine_name = getattr(backend, "engine_name", "flint_sioq_mock")
        else:
            if not lib_path or not model_dir:
                raise ValueError("lib_path and model_dir are required when backend is not provided")
            vocab_size = _load_vocab_size(model_dir, self.tok)
            self.backend = _CTypesFlintBackend(
                lib_path=lib_path,
                model_dir=model_dir,
                dflash_dir=dflash_dir,
                max_ctx=self.max_ctx,
                max_seats=self.max_seats,
                use_graphs=use_graphs,
                tp_size=self.tp_size,
                kv_cache_dir=self.kv_cache_dir,
                vocab_size=vocab_size,
            )
            self.use_dflash = self.backend.use_dflash
            self.info = self.backend.info
            self.engine_name = self.backend.engine_name
            if use_graphs:
                warm_ids = self.tok.encode("<|user|>Hello<|assistant|>").ids
                self.backend.warm_graphs(warm_ids)

        self.prefix_cache = KVPrefixCache(
            max_entries=256,
            min_prefix_tokens=kv_prefix_min_tokens,
            cache_dir=self.kv_cache_dir,
        )
        self.prefix_namespace = f"{self.engine_name}:{getattr(self.backend, 'kv_abi_hash', 0)}:{getattr(self.backend, 'tokenizer_hash', 0)}"

        self.metrics_lock = threading.Lock()
        self.requests_running = 0
        self.requests_waiting = 0
        self.prompt_tokens_total = 0
        self.generation_tokens_total = 0
        self.mtp_accepted_total = 0
        self.mtp_drafted_total = 0
        self.decode_seconds_sum = 0.0
        self.requests_5xx = 0
        self.last_prompt_tokens = 0
        self.batches_total = 0
        self.batched_requests_total = 0
        self.cancelled_requests_total = 0

        # Background micro-batching scheduler
        self._sched_cond = threading.Condition()
        self._sched_queue: List[_ScheduledRequest] = []
        self._sched_stop = False
        self._closed = False
        self._sched_thread = threading.Thread(target=self._scheduler_loop, name="flint-batch-scheduler", daemon=True)
        self._sched_thread.start()

    @property
    def kv_cache_hits(self) -> int:
        return self.prefix_cache.hits

    @property
    def kv_cache_misses(self) -> int:
        return self.prefix_cache.misses

    def render_metrics(self) -> str:
        with self.metrics_lock:
            kv_ratio = min(1.0, self.last_prompt_tokens / max(1, self.max_ctx)) if self.requests_running > 0 else 0.0
            pstats = self.prefix_cache.stats()
            lines = [
                f"tensorfold:requests_running {self.requests_running}",
                f"tensorfold:requests_waiting {self.requests_waiting}",
                f"tensorfold:kv_cache_usage_ratio {kv_ratio:.6f}",
                f"tensorfold:prompt_tokens_total {self.prompt_tokens_total}",
                f"tensorfold:generation_tokens_total {self.generation_tokens_total}",
                f"tensorfold:mtp_accepted_total {self.mtp_accepted_total}",
                f"tensorfold:mtp_drafted_total {self.mtp_drafted_total}",
                f"tensorfold:request_decode_seconds_sum {self.decode_seconds_sum:.6f}",
                f"tensorfold:kv_prefix_cache_hits_total {pstats['hits']}",
                f"tensorfold:kv_prefix_cache_misses_total {pstats['misses']}",
                f"tensorfold:kv_prefix_matched_tokens_total {pstats['matched_tokens_total']}",
                f"tensorfold:kv_prefix_reused_tokens_total {pstats['reused_tokens_total']}",
                f"tensorfold:batches_total {self.batches_total}",
                f"tensorfold:batched_requests_total {self.batched_requests_total}",
                f"tensorfold:cancelled_requests_total {self.cancelled_requests_total}",
                f'tensorfold:requests_total{{status="500"}} {self.requests_5xx}',
            ]
        return "\n".join(lines) + "\n"

    def format_chat(
        self,
        messages: List[dict],
        tools: Optional[List[Dict[str, Any]]] = None,
        enable_thinking: Optional[bool] = None,
    ) -> str:
        eff_think = self.default_enable_thinking if enable_thinking is None else bool(enable_thinking)
        text, _ = format_flint_chat(messages, tools=tools, enable_thinking=eff_think)
        return text

    def _decode_ids(self, ids: List[int]) -> str:
        if not ids:
            return ""
        return self.tok.decode(ids, skip_special_tokens=True)

    def _compute_finish_reason(
        self,
        out_ids: List[int],
        max_tokens: int,
        hit_stop: bool = False,
        has_tool_calls: bool = False,
    ) -> str:
        if has_tool_calls:
            return "tool_calls"
        if hit_stop:
            return "stop"
        if len(out_ids) >= max_tokens and (not out_ids or out_ids[-1] not in self.eos_set):
            return "length"
        return "stop"

    def _record_stats(self, st: FlintStats, used_df: bool, n_prompt_fallback: int, n_gen_fallback: int) -> None:
        with self.metrics_lock:
            self.prompt_tokens_total += int(st.prompt_tokens or n_prompt_fallback)
            self.generation_tokens_total += int(st.generated_tokens or n_gen_fallback)
            self.mtp_accepted_total += int(st.accepted_drafts)
            self.mtp_drafted_total += int(st.verify_rounds) * 4 if used_df else 0
            self.decode_seconds_sum += float(st.decode_s)

    def _submit(
        self,
        prompt_text: str,
        sampling: SamplingParams,
        draft: Optional[bool],
        stream: bool,
        cancel_event: Optional[threading.Event] = None,
        prompt_cache_key: Optional[str] = None,
    ) -> _ScheduledRequest:
        enc = self.tok.encode(prompt_text)
        ids = [int(x) for x in enc.ids]
        if not ids:
            raise BadRequestError("prompt encoded to zero tokens", param="messages")
        if len(ids) > self.max_ctx:
            raise BadRequestError(
                f"prompt length {len(ids)} exceeds max_ctx {self.max_ctx}",
                param="messages",
            )
        lookup = self.prefix_cache.lookup(ids, namespace=self.prefix_namespace, extra_key=prompt_cache_key)
        req = _ScheduledRequest(
            prompt_ids=ids,
            sampling=sampling,
            draft=draft,
            prefix_lookup=lookup,
            prefix_namespace=self.prefix_namespace,
            prompt_cache_key=prompt_cache_key,
            stream=stream,
            cancel_event=cancel_event if cancel_event is not None else threading.Event(),
        )
        with self._sched_cond:
            if self._closed:
                raise RuntimeError("runtime is closed")
            self._sched_queue.append(req)
            with self.metrics_lock:
                self.requests_waiting += 1
            self._sched_cond.notify()
        return req

    def _can_batch(self, req: _ScheduledRequest) -> bool:
        if req.stream:
            return False
        if not getattr(self.backend, "supports_batching", False):
            return False
        # Backend with greedy-only concurrent batching only batches greedy requests
        if not req.sampling.is_greedy and not getattr(self.backend, "supports_sampled_batching", False):
            return False
        return True

    def _take_next_batch(self) -> Optional[List[_ScheduledRequest]]:
        with self._sched_cond:
            while not self._sched_queue and not self._sched_stop:
                self._sched_cond.wait()
            if self._sched_stop and not self._sched_queue:
                return None

            # Drop any already-cancelled requests at head
            while self._sched_queue and self._sched_queue[0].cancel_event.is_set():
                dropped = self._sched_queue.pop(0)
                with self.metrics_lock:
                    self.requests_waiting = max(0, self.requests_waiting - 1)
                    self.cancelled_requests_total += 1
                dropped.events.put(_StreamEvent("done", result=GenerationResult(
                    text="", out_ids=[], stats=FlintStats(),
                    matched_prefix_tokens=dropped.prefix_lookup.matched_tokens,
                    prefix_cache_key=dropped.prefix_lookup.cache_key,
                    finish_reason="stop", cancelled=True,
                )))

            if not self._sched_queue:
                return []

            first = self._sched_queue[0]
            if self.max_batch_size > 1 and self._can_batch(first):
                deadline = time.monotonic() + self.batch_wait_s
                while len(self._sched_queue) < self.max_batch_size and self.batch_wait_s > 0.0:
                    batchable_count = sum(1 for r in self._sched_queue if self._can_batch(r) and not r.cancel_event.is_set())
                    if batchable_count >= self.max_batch_size:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    self._sched_cond.wait(timeout=remaining)

                batch: List[_ScheduledRequest] = []
                keep: List[_ScheduledRequest] = []
                for r in self._sched_queue:
                    if r.cancel_event.is_set():
                        with self.metrics_lock:
                            self.requests_waiting = max(0, self.requests_waiting - 1)
                            self.cancelled_requests_total += 1
                        r.events.put(_StreamEvent("done", result=GenerationResult(
                            text="", out_ids=[], stats=FlintStats(),
                            matched_prefix_tokens=r.prefix_lookup.matched_tokens,
                            prefix_cache_key=r.prefix_lookup.cache_key,
                            finish_reason="stop", cancelled=True,
                        )))
                    elif len(batch) < self.max_batch_size and self._can_batch(r):
                        batch.append(r)
                    else:
                        keep.append(r)
                self._sched_queue = keep
                with self.metrics_lock:
                    self.requests_waiting = max(0, self.requests_waiting - len(batch))
                    self.requests_running += len(batch)
                    if batch:
                        self.last_prompt_tokens = max(len(r.prompt_ids) for r in batch)
                return batch

            single = self._sched_queue.pop(0)
            with self.metrics_lock:
                self.requests_waiting = max(0, self.requests_waiting - 1)
                self.requests_running += 1
                self.last_prompt_tokens = len(single.prompt_ids)
            return [single]

    def _scheduler_loop(self) -> None:
        while True:
            batch = self._take_next_batch()
            if batch is None:
                return
            if not batch:
                continue
            try:
                if len(batch) > 1:
                    self._execute_batch(batch)
                else:
                    self._execute_single(batch[0])
            finally:
                with self.metrics_lock:
                    self.requests_running = max(0, self.requests_running - len(batch))

    def _execute_batch(self, batch: List[_ScheduledRequest]) -> None:
        with self.metrics_lock:
            self.batches_total += 1
            self.batched_requests_total += len(batch)
        try:
            raw_results = self.backend.generate_batch(batch, eos_token_ids=self.eos_token_ids)
        except Exception as exc:
            with self.metrics_lock:
                self.requests_5xx += len(batch)
            for r in batch:
                r.events.put(_StreamEvent("error", error=exc))
            return

        for r, item in zip(batch, raw_results):
            out_ids, st, cached_tokens = item
            text = self._decode_ids(out_ids)
            used_df = self.use_dflash if r.draft is None else (r.draft and self.use_dflash)
            self._record_stats(st, used_df=used_df, n_prompt_fallback=len(r.prompt_ids), n_gen_fallback=len(out_ids))
            self.prefix_cache.record(
                r.prompt_ids, namespace=r.prefix_namespace,
                extra_key=r.prompt_cache_key, reused_tokens=cached_tokens,
            )
            r.events.put(_StreamEvent("done", result=GenerationResult(
                text=text,
                out_ids=list(out_ids),
                stats=st,
                cached_tokens=int(cached_tokens),
                matched_prefix_tokens=r.prefix_lookup.matched_tokens,
                prefix_cache_key=r.prefix_lookup.cache_key,
                cancelled=r.cancel_event.is_set(),
            )))

    def _execute_single(self, req: _ScheduledRequest) -> None:
        used_df = self.use_dflash if req.draft is None else (req.draft and self.use_dflash)
        try:
            if req.stream and hasattr(self.backend, "generate_stream"):
                def _emit(tid: int) -> None:
                    req.events.put(_StreamEvent("token", token_id=int(tid)))

                out_ids, st, cached_tokens = self.backend.generate_stream(
                    req.prompt_ids,
                    req.sampling,
                    draft=req.draft,
                    prefix_lookup=req.prefix_lookup,
                    eos_token_ids=self.eos_token_ids,
                    on_token=_emit,
                    cancel_event=req.cancel_event,
                )
            else:
                out_ids, st, cached_tokens = self._call_backend_generate(req)
                if req.stream:
                    for tid in out_ids:
                        if req.cancel_event.is_set():
                            break
                        req.events.put(_StreamEvent("token", token_id=int(tid)))
        except Exception as exc:
            with self.metrics_lock:
                self.requests_5xx += 1
            req.events.put(_StreamEvent("error", error=exc))
            return

        if req.cancel_event.is_set():
            with self.metrics_lock:
                self.cancelled_requests_total += 1
        text = self._decode_ids(out_ids)
        self._record_stats(st, used_df=used_df, n_prompt_fallback=len(req.prompt_ids), n_gen_fallback=len(out_ids))
        self.prefix_cache.record(
            req.prompt_ids, namespace=req.prefix_namespace,
            extra_key=req.prompt_cache_key, reused_tokens=cached_tokens,
        )
        req.events.put(_StreamEvent("done", result=GenerationResult(
            text=text,
            out_ids=list(out_ids),
            stats=st,
            cached_tokens=int(cached_tokens),
            matched_prefix_tokens=req.prefix_lookup.matched_tokens,
            prefix_cache_key=req.prefix_lookup.cache_key,
            cancelled=req.cancel_event.is_set(),
        )))

    def _call_backend_generate(self, req: _ScheduledRequest) -> Tuple[List[int], FlintStats, int]:
        try:
            res = self.backend.generate(
                req.prompt_ids,
                req.sampling,
                draft=req.draft,
                prefix_lookup=req.prefix_lookup,
                eos_token_ids=self.eos_token_ids,
            )
        except TypeError:
            res = self.backend.generate(req.prompt_ids, req.sampling, draft=req.draft)
        if len(res) == 2:
            out_ids, st = res
            return out_ids, st, 0
        return res

    def generate(
        self,
        prompt_text: str,
        max_tokens: int = 256,
        draft: Optional[bool] = None,
        sampling: Optional[SamplingParams] = None,
        prompt_cache_key: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> GenerationResult:
        eff_sampling = sampling if sampling is not None else SamplingParams(max_tokens=max_tokens)
        req = self._submit(
            prompt_text, eff_sampling, draft=draft, stream=False,
            cancel_event=cancel_event, prompt_cache_key=prompt_cache_key,
        )
        while True:
            ev = req.events.get()
            if ev.kind == "error":
                assert ev.error is not None
                raise ev.error
            if ev.kind == "done":
                assert ev.result is not None
                return ev.result

    def stream_generate(
        self,
        prompt_text: str,
        sampling: SamplingParams,
        draft: Optional[bool] = None,
        prompt_cache_key: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Tuple[str, Any]]:
        """
        Yields:
          ("text", delta_str)   — incremental decoded text safe across UTF-8 multi-token chars
          ("done", GenerationResult)
        """
        cancel = cancel_event if cancel_event is not None else threading.Event()
        req = self._submit(
            prompt_text, sampling, draft=draft, stream=True,
            cancel_event=cancel, prompt_cache_key=prompt_cache_key,
        )
        emitted_ids: List[int] = []
        emitted_text = ""

        while True:
            ev = req.events.get()
            if ev.kind == "token":
                if cancel.is_set():
                    continue
                assert ev.token_id is not None
                emitted_ids.append(ev.token_id)
                decoded = self._decode_ids(emitted_ids)
                # Hold back trailing replacement char while a multi-byte UTF-8 sequence is incomplete.
                if decoded.endswith("\ufffd"):
                    continue
                if len(decoded) > len(emitted_text):
                    delta = decoded[len(emitted_text) :]
                    emitted_text = decoded
                    yield ("text", delta)
            elif ev.kind == "error":
                assert ev.error is not None
                raise ev.error
            elif ev.kind == "done":
                assert ev.result is not None
                if not cancel.is_set() and len(ev.result.text) > len(emitted_text):
                    tail = ev.result.text[len(emitted_text) :]
                    if tail:
                        yield ("text", tail)
                yield ("done", ev.result)
                return

    def close(self) -> None:
        with self._sched_cond:
            self._closed = True
            self._sched_stop = True
            self._sched_cond.notify_all()
        self._sched_thread.join(timeout=5.0)
        if hasattr(self.backend, "close"):
            self.backend.close()


class _StreamingOutputParser:
    """
    Incremental SSE parser separating:
      - `<think>...</think>` -> `reasoning` (or stripped when `enable_thinking=False`)
      - `<tool_call>...</tool_call>` -> OpenAI `tool_calls` events (prose/fence-safe)
      - normal text -> `content` (with optional stop-sequence holdback)
    """

    def __init__(
        self,
        enable_thinking: bool,
        prompt_opened_think: bool,
        tools: Optional[List[Dict[str, Any]]] = None,
        stop_seqs: Sequence[str] = (),
    ):
        self.enable_thinking = enable_thinking
        self.in_think = bool(prompt_opened_think)
        self.tool_schemas = _build_tool_schemas(tools)
        self.stop_seqs = tuple(s for s in stop_seqs if s)
        self.max_stop_len = max((len(s) for s in self.stop_seqs), default=0)
        self.buf = ""
        self.in_tool = False
        self.tool_buf = ""
        self.tool_count = 0
        self.stopped = False
        self.in_fence: Optional[str] = None
        self.at_line_start = True
        self.inline_ticks = 0
        self.prev_char = ""
        self._strip_leading_after_think = False

    def _longest_tag_prefix(self, text: str, tag: str) -> int:
        max_k = min(len(text), len(tag) - 1)
        for k in range(max_k, 0, -1):
            if text.endswith(tag[:k]):
                return k
        return 0

    def feed(self, delta: str) -> List[Tuple[str, Any]]:
        if self.stopped or not delta:
            return []
        self.buf += delta
        return self._drain(final=False)

    def finish(self) -> List[Tuple[str, Any]]:
        if self.stopped:
            return []
        return self._drain(final=True)

    def _emit_content(self, events: List[Tuple[str, Any]], chunk: str) -> None:
        if not chunk:
            return
        if self._strip_leading_after_think:
            chunk = chunk.lstrip()
            if not chunk:
                return
            self._strip_leading_after_think = False
        events.append(("content", chunk))
        # Maintain simple code-fence / inline-code tracking for prose safety
        i = 0
        n = len(chunk)
        while i < n:
            if self.inline_ticks == 0 and self.at_line_start:
                if chunk.startswith("```", i) or chunk.startswith("~~~", i):
                    m = chunk[i : i + 3]
                    if self.in_fence is None:
                        self.in_fence = m
                    elif self.in_fence == m:
                        self.in_fence = None
                    self.at_line_start = False
                    self.prev_char = m[-1]
                    i += 3
                    continue
            if self.in_fence is None and chunk[i] == "`":
                j = i
                while j < n and chunk[j] == "`":
                    j += 1
                tlen = j - i
                if self.inline_ticks == 0:
                    self.inline_ticks = tlen
                elif self.inline_ticks == tlen:
                    self.inline_ticks = 0
                self.at_line_start = False
                self.prev_char = "`"
                i = j
                continue
            self.at_line_start = chunk[i] == "\n"
            self.prev_char = chunk[i]
            i += 1

    def _emit_reasoning(self, events: List[Tuple[str, Any]], chunk: str) -> None:
        if self.enable_thinking and chunk:
            events.append(("reasoning", chunk))

    def _drain(self, final: bool) -> List[Tuple[str, Any]]:
        events: List[Tuple[str, Any]] = []
        while self.buf:
            if self.in_tool:
                close_idx = self.buf.find(_TOOL_CLOSE)
                if close_idx == -1:
                    if not final:
                        break
                    # Unclosed `<tool_call>` at EOF -> flush literally as content
                    self.in_tool = False
                    raw = _TOOL_OPEN + self.tool_buf + self.buf
                    self.tool_buf = ""
                    self.buf = ""
                    self._emit_content(events, raw)
                    break
                inner = self.tool_buf + self.buf[:close_idx]
                self.buf = self.buf[close_idx + len(_TOOL_CLOSE) :]
                self.tool_buf = ""
                self.in_tool = False
                parsed = _parse_tool_call_body(inner, self.tool_schemas)
                if parsed is not None:
                    events.append(("tool_call", (self.tool_count, parsed)))
                    self.tool_count += 1
                else:
                    self._emit_content(events, _TOOL_OPEN + inner + _TOOL_CLOSE)
                continue

            if self.in_think:
                close_idx = self.buf.find(_THINK_CLOSE)
                if close_idx != -1:
                    self._emit_reasoning(events, self.buf[:close_idx])
                    self.buf = self.buf[close_idx + len(_THINK_CLOSE) :]
                    self.in_think = False
                    self._strip_leading_after_think = True
                    continue
                if final:
                    self._emit_reasoning(events, self.buf)
                    self.buf = ""
                    break
                hold = self._longest_tag_prefix(self.buf, _THINK_CLOSE)
                safe_len = len(self.buf) - hold
                if safe_len > 0:
                    self._emit_reasoning(events, self.buf[:safe_len])
                    self.buf = self.buf[safe_len:]
                break

            # Normal content mode: check stop sequences first
            stop_idx, _stop_str = find_stop_sequence(self.buf, self.stop_seqs)
            think_idx = self.buf.find(_THINK_OPEN)
            tool_idx = -1
            if self.in_fence is None and self.inline_ticks == 0:
                search_from = 0
                need_more = False
                while True:
                    candidate = self.buf.find(_TOOL_OPEN, search_from)
                    if candidate == -1:
                        break
                    # Wait for one more char across chunk boundaries to detect `"<tool_call>"`
                    if candidate + len(_TOOL_OPEN) == len(self.buf) and not final:
                        if think_idx != -1 and think_idx < candidate:
                            break
                        if candidate > 0:
                            self._emit_content(events, self.buf[:candidate])
                            self.buf = self.buf[candidate:]
                        need_more = True
                        break
                    prev = self.buf[candidate - 1] if candidate > 0 else self.prev_char
                    after_idx = candidate + len(_TOOL_OPEN)
                    quoted = (
                        prev in ('"', "'")
                        and after_idx < len(self.buf)
                        and self.buf[after_idx] in ('"', "'")
                    )
                    if not quoted:
                        tool_idx = candidate
                        break
                    search_from = candidate + len(_TOOL_OPEN)
                if need_more:
                    break

            # Earliest special marker
            markers = [(idx, kind) for idx, kind in ((stop_idx, "stop"), (think_idx, "think"), (tool_idx, "tool")) if idx != -1]
            if markers:
                markers.sort(key=lambda pair: pair[0])
                idx, kind = markers[0]
                if kind == "stop":
                    if idx > 0:
                        self._emit_content(events, self.buf[:idx])
                    self.buf = ""
                    self.stopped = True
                    events.append(("stop", None))
                    break
                if kind == "think":
                    if idx > 0:
                        self._emit_content(events, self.buf[:idx])
                    self.buf = self.buf[idx + len(_THINK_OPEN) :]
                    self.in_think = True
                    continue
                if kind == "tool":
                    if idx > 0:
                        self._emit_content(events, self.buf[:idx])
                    self.buf = self.buf[idx + len(_TOOL_OPEN) :]
                    self.in_tool = True
                    self.tool_buf = ""
                    continue

            if final:
                self._emit_content(events, self.buf)
                self.buf = ""
                break

            hold = max(
                self._longest_tag_prefix(self.buf, _THINK_OPEN),
                self._longest_tag_prefix(self.buf, _TOOL_OPEN),
                max(0, self.max_stop_len - 1),
            )
            # Also hold 1 trailing char if it's a quote char that could precede `"<tool_call>"`
            if self.buf.endswith(('"', "'")) and hold == 0:
                hold = 0
            safe_len = len(self.buf) - hold
            if safe_len > 0:
                self._emit_content(events, self.buf[:safe_len])
                self.buf = self.buf[safe_len:]
            break
        return events


def _build_usage(res: GenerationResult) -> Dict[str, Any]:
    prompt_toks = int(res.stats.prompt_tokens or 0)
    comp_toks = int(res.stats.generated_tokens or len(res.out_ids))
    usage: Dict[str, Any] = {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": prompt_toks + comp_toks,
    }
    if res.cached_tokens > 0 or res.matched_prefix_tokens > 0:
        usage["prompt_tokens_details"] = {"cached_tokens": int(res.cached_tokens)}
    return usage


def _build_timings(res: GenerationResult) -> Dict[str, Any]:
    gen = int(res.stats.generated_tokens or len(res.out_ids))
    return {
        "prefill_s": round(res.stats.prefill_s, 4),
        "decode_s": round(res.stats.decode_s, 4),
        "decode_tps": round(max(1, gen - 1) / max(1e-6, res.stats.decode_s), 2),
        "verify_rounds": int(res.stats.verify_rounds),
        "accepted_drafts": int(res.stats.accepted_drafts),
        "prefix_cache_key": res.prefix_cache_key,
        "matched_prefix_tokens": int(res.matched_prefix_tokens),
        "cached_tokens": int(res.cached_tokens),
    }


def make_handler(rt: FlintRuntime, model_name: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _json(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _error(self, code: int, message: str, err_type: str = "invalid_request_error", param: Optional[str] = None):
            payload: Dict[str, Any] = {"message": message, "type": err_type}
            if param is not None:
                payload["param"] = param
            self._json(code, {"error": payload})

        def _start_sse(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()

        def _send_sse(self, obj: Dict[str, Any]) -> bool:
            chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def _send_sse_done(self) -> bool:
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/health":
                self._json(200, {
                    "status": "ok",
                    "model": model_name,
                    "tp": rt.tp_size,
                    "load_s": round(rt.info.load_s, 3),
                    "engine": rt.engine_name,
                    "dflash": rt.use_dflash,
                    "streaming": bool(getattr(rt.backend, "supports_streaming", True)),
                    "batching": bool(getattr(rt.backend, "supports_batching", False)),
                    "default_enable_thinking": rt.default_enable_thinking,
                })
            elif path == "/metrics":
                body = rt.render_metrics().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            elif path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            elif path == "/v1/sioq/switch/cost":
                q = parse_qs(parsed.query)
                req_model = (q.get("model") or [model_name])[0]
                is_resident = (req_model == model_name or req_model in model_name or model_name in req_model)
                with rt.metrics_lock:
                    inflight = rt.requests_running + rt.requests_waiting
                    queued = rt.requests_waiting
                self._json(200, {
                    "resident": is_resident,
                    "active_model": model_name,
                    "requested_model": req_model,
                    "est_switch_ms": 0 if is_resident else 60000,
                    "inflight": inflight,
                    "queued": queued,
                    "engine": rt.engine_name,
                })
            elif path == "/v1/sioq/switch/stats":
                with rt.metrics_lock:
                    inflight = rt.requests_running
                    queued = rt.requests_waiting
                    batches = rt.batches_total
                    batched_reqs = rt.batched_requests_total
                    cancelled = rt.cancelled_requests_total
                pstats = rt.prefix_cache.stats()
                self._json(200, {
                    "active_model": model_name,
                    "engine": rt.engine_name,
                    "tp": rt.tp_size,
                    "load_s": round(rt.info.load_s, 3),
                    "inflight": inflight,
                    "queued": queued,
                    "batches_total": batches,
                    "batched_requests_total": batched_reqs,
                    "cancelled_requests_total": cancelled,
                    "kv_cache_hits": pstats["hits"],
                    "kv_cache_misses": pstats["misses"],
                    "kv_prefix_cache": pstats,
                })
            else:
                self._error(404, "not found", err_type="not_found_error")

        def _read_json_body(self) -> Dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise BadRequestError("invalid Content-Length header") from exc
            if length < 0:
                raise BadRequestError("negative Content-Length header")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BadRequestError(f"invalid JSON body: {exc}") from exc
            if not isinstance(obj, dict):
                raise BadRequestError("request body must be a JSON object")
            return obj

        def do_POST(self):
            path = urlparse(self.path).path
            if path not in ("/v1/chat/completions", "/v1/completions"):
                self._error(404, "not found", err_type="not_found_error")
                return

            try:
                req = self._read_json_body()
                sampling = parse_sampling_params(req, rt.max_ctx)
                draft_arg = req.get("draft", None)
                if draft_arg is not None and not isinstance(draft_arg, bool):
                    raise BadRequestError("draft must be a boolean", param="draft")
                draft_opt = None if draft_arg is None else bool(draft_arg)
                stream = bool(req.get("stream", False))
                stream_options = req.get("stream_options") if isinstance(req.get("stream_options"), dict) else {}
                include_usage = bool(stream_options.get("include_usage", False))
                prompt_cache_key = req.get("prompt_cache_key")
                if prompt_cache_key is not None and not isinstance(prompt_cache_key, str):
                    raise BadRequestError("prompt_cache_key must be a string", param="prompt_cache_key")

                if path == "/v1/chat/completions":
                    messages = req.get("messages", [])
                    if not isinstance(messages, list):
                        raise BadRequestError("messages must be an array", param="messages")
                    tools = req.get("tools")
                    if tools is not None and not isinstance(tools, list):
                        raise BadRequestError("tools must be an array", param="tools")
                    enable_thinking = resolve_enable_thinking(req, default=rt.default_enable_thinking)
                    prompt, prompt_opened_think = format_flint_chat(
                        messages, tools=tools, enable_thinking=enable_thinking,
                    )
                    if stream:
                        self._handle_chat_stream(
                            prompt, sampling, draft_opt, prompt_cache_key,
                            include_usage, enable_thinking, prompt_opened_think, tools,
                        )
                    else:
                        self._handle_chat_sync(
                            prompt, sampling, draft_opt, prompt_cache_key,
                            enable_thinking, prompt_opened_think, tools,
                        )
                else:
                    prompt = req.get("prompt", "")
                    if not isinstance(prompt, str):
                        raise BadRequestError("prompt must be a string", param="prompt")
                    if stream:
                        self._handle_completion_stream(prompt, sampling, draft_opt, prompt_cache_key, include_usage)
                    else:
                        self._handle_completion_sync(prompt, sampling, draft_opt, prompt_cache_key)
            except BadRequestError as exc:
                self._error(400, exc.message, err_type="invalid_request_error", param=exc.param)
            except Exception as exc:
                self._error(500, str(exc), err_type="server_error")

        def _handle_chat_sync(
            self,
            prompt: str,
            sampling: SamplingParams,
            draft_opt: Optional[bool],
            prompt_cache_key: Optional[str],
            enable_thinking: bool,
            prompt_opened_think: bool,
            tools: Optional[List[Dict[str, Any]]],
        ) -> None:
            res = rt.generate(
                prompt, sampling=sampling, draft=draft_opt, prompt_cache_key=prompt_cache_key,
            )
            text = res.text
            hit_stop = False
            stop_idx, _ = find_stop_sequence(text, sampling.stop)
            if stop_idx != -1:
                text = text[:stop_idx]
                hit_stop = True

            reasoning, body = split_thinking_and_content(
                text, enable_thinking=enable_thinking, prompt_opened_think=prompt_opened_think,
            )
            content, tool_calls = parse_tool_calls(body, tools=tools)
            fin = rt._compute_finish_reason(
                res.out_ids, sampling.max_tokens, hit_stop=hit_stop, has_tool_calls=bool(tool_calls),
            )
            message: Dict[str, Any] = {
                "role": "assistant",
                "content": None if (tool_calls and not content) else content,
            }
            if reasoning is not None:
                message["reasoning_content"] = reasoning
            if tool_calls:
                message["tool_calls"] = tool_calls

            self._json(200, {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": [{"index": 0, "message": message, "finish_reason": fin}],
                "usage": _build_usage(res),
                "timings": _build_timings(res),
            })

        def _handle_chat_stream(
            self,
            prompt: str,
            sampling: SamplingParams,
            draft_opt: Optional[bool],
            prompt_cache_key: Optional[str],
            include_usage: bool,
            enable_thinking: bool,
            prompt_opened_think: bool,
            tools: Optional[List[Dict[str, Any]]],
        ) -> None:
            cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            cancel_event = threading.Event()
            parser = _StreamingOutputParser(
                enable_thinking=enable_thinking,
                prompt_opened_think=prompt_opened_think,
                tools=tools,
                stop_seqs=sampling.stop,
            )

            self._start_sse()

            def _chunk(delta: Dict[str, Any], finish_reason: Optional[str] = None) -> Dict[str, Any]:
                return {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }

            if not self._send_sse(_chunk({"role": "assistant", "content": ""})):
                cancel_event.set()
                return

            has_tool_calls = False
            hit_stop = False
            final_res: Optional[GenerationResult] = None

            def _dispatch(events: List[Tuple[str, Any]]) -> bool:
                nonlocal has_tool_calls, hit_stop
                for kind, payload in events:
                    if kind == "content":
                        if not self._send_sse(_chunk({"content": payload})):
                            return False
                    elif kind == "reasoning":
                        if not self._send_sse(_chunk({"reasoning_content": payload})):
                            return False
                    elif kind == "tool_call":
                        idx, tc = payload
                        has_tool_calls = True
                        tc_delta = {
                            "tool_calls": [{
                                "index": idx,
                                "id": tc["id"],
                                "type": "function",
                                "function": tc["function"],
                            }]
                        }
                        if not self._send_sse(_chunk(tc_delta)):
                            return False
                    elif kind == "stop":
                        hit_stop = True
                        return True
                return True

            try:
                for kind, payload in rt.stream_generate(
                    prompt, sampling=sampling, draft=draft_opt,
                    prompt_cache_key=prompt_cache_key, cancel_event=cancel_event,
                ):
                    if kind == "text":
                        if not _dispatch(parser.feed(payload)):
                            cancel_event.set()
                            return
                        if hit_stop:
                            cancel_event.set()
                    elif kind == "done":
                        final_res = payload
                        if not hit_stop and not cancel_event.is_set():
                            if not _dispatch(parser.finish()):
                                cancel_event.set()
                                return
            except Exception as exc:
                self._send_sse({"error": {"message": str(exc), "type": "server_error"}})
                return

            if final_res is None:
                return
            fin = rt._compute_finish_reason(
                final_res.out_ids, sampling.max_tokens, hit_stop=hit_stop, has_tool_calls=has_tool_calls,
            )
            if not self._send_sse(_chunk({}, finish_reason=fin)):
                return
            if include_usage:
                usage_chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": _build_usage(final_res),
                }
                if not self._send_sse(usage_chunk):
                    return
            self._send_sse_done()

        def _handle_completion_sync(
            self,
            prompt: str,
            sampling: SamplingParams,
            draft_opt: Optional[bool],
            prompt_cache_key: Optional[str],
        ) -> None:
            res = rt.generate(
                prompt, sampling=sampling, draft=draft_opt, prompt_cache_key=prompt_cache_key,
            )
            text = res.text
            hit_stop = False
            stop_idx, _ = find_stop_sequence(text, sampling.stop)
            if stop_idx != -1:
                text = text[:stop_idx]
                hit_stop = True
            fin = rt._compute_finish_reason(res.out_ids, sampling.max_tokens, hit_stop=hit_stop)
            self._json(200, {
                "id": f"cmpl-{uuid.uuid4().hex[:12]}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": [{"index": 0, "text": text, "finish_reason": fin}],
                "usage": _build_usage(res),
                "timings": _build_timings(res),
            })

        def _handle_completion_stream(
            self,
            prompt: str,
            sampling: SamplingParams,
            draft_opt: Optional[bool],
            prompt_cache_key: Optional[str],
            include_usage: bool,
        ) -> None:
            cmpl_id = f"cmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            cancel_event = threading.Event()
            max_stop_len = max((len(s) for s in sampling.stop), default=0)
            hold_buf = ""
            hit_stop = False
            final_res: Optional[GenerationResult] = None

            self._start_sse()

            def _chunk(text: str, finish_reason: Optional[str] = None) -> Dict[str, Any]:
                return {
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
                }

            try:
                for kind, payload in rt.stream_generate(
                    prompt, sampling=sampling, draft=draft_opt,
                    prompt_cache_key=prompt_cache_key, cancel_event=cancel_event,
                ):
                    if kind == "text":
                        if hit_stop:
                            continue
                        hold_buf += payload
                        stop_idx, _ = find_stop_sequence(hold_buf, sampling.stop)
                        if stop_idx != -1:
                            if stop_idx > 0:
                                if not self._send_sse(_chunk(hold_buf[:stop_idx])):
                                    cancel_event.set()
                                    return
                            hold_buf = ""
                            hit_stop = True
                            cancel_event.set()
                            continue
                        safe_len = len(hold_buf) - max(0, max_stop_len - 1)
                        if safe_len > 0:
                            if not self._send_sse(_chunk(hold_buf[:safe_len])):
                                cancel_event.set()
                                return
                            hold_buf = hold_buf[safe_len:]
                    elif kind == "done":
                        final_res = payload
                        if not hit_stop and hold_buf:
                            stop_idx, _ = find_stop_sequence(hold_buf, sampling.stop)
                            out = hold_buf[:stop_idx] if stop_idx != -1 else hold_buf
                            if stop_idx != -1:
                                hit_stop = True
                            if out and not self._send_sse(_chunk(out)):
                                return
            except Exception as exc:
                self._send_sse({"error": {"message": str(exc), "type": "server_error"}})
                return

            if final_res is None:
                return
            fin = rt._compute_finish_reason(final_res.out_ids, sampling.max_tokens, hit_stop=hit_stop)
            if not self._send_sse(_chunk("", finish_reason=fin)):
                return
            if include_usage:
                self._send_sse({
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": _build_usage(final_res),
                })
            self._send_sse_done()

    return Handler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _parse_eos_ids(raw: Optional[str]) -> Tuple[int, ...]:
    if not raw:
        return DEFAULT_EOS_TOKEN_IDS
    vals = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        vals.append(int(p))
    return tuple(vals) if vals else DEFAULT_EOS_TOKEN_IDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dflash", default=None)
    ap.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--seats", type=int, default=4)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--kv-cache-dir", default=None)
    ap.add_argument("--disable-thinking", action="store_true", help="Default chat_template enable_thinking to False")
    ap.add_argument("--max-batch-size", type=int, default=None, help="Max concurrent micro-batch size (defaults to --seats)")
    ap.add_argument("--batch-wait-ms", type=float, default=4.0, help="Micro-batch coalescing window in milliseconds")
    ap.add_argument("--kv-prefix-min-tokens", type=int, default=32, help="Minimum shared prefix length for cache hits")
    ap.add_argument("--eos-token-ids", default=None, help="Comma-separated EOS token IDs override")
    args = ap.parse_args()

    rt = FlintRuntime(
        args.lib,
        args.model,
        args.dflash,
        args.ctx,
        args.seats,
        1,
        args.kv_cache_dir,
        tp_size=args.tp,
        disable_thinking=args.disable_thinking,
        max_batch_size=args.max_batch_size,
        batch_wait_ms=args.batch_wait_ms,
        kv_prefix_min_tokens=args.kv_prefix_min_tokens,
        eos_token_ids=_parse_eos_ids(args.eos_token_ids),
    )
    print(
        f"[flint_openai_server] Serving {args.model_name} on http://{args.host}:{args.port} "
        f"(tp={rt.tp_size}, load={rt.info.load_s:.2f}s, dflash={rt.use_dflash}, "
        f"stream={getattr(rt.backend, 'supports_streaming', False)}, "
        f"batch={getattr(rt.backend, 'supports_batching', False)}, "
        f"think_default={rt.default_enable_thinking})",
        flush=True,
    )
    srv = ReusableThreadingHTTPServer((args.host, args.port), make_handler(rt, args.model_name))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        rt.close()


if __name__ == "__main__":
    main()
