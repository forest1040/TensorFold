#!/usr/bin/env python3
"""
Comprehensive Verification, Quality, Tool-Calling, 256K Needle & Alternating A/B
Benchmark Suite for Flint 1.1 SiOQ Engines (CUDA sm_121a & HIP gfx1151).

Runs all tests in a single persistent engine session (avoiding unified-RAM reload churn).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tokenizers import Tokenizer


class SimpleTok:
    def __init__(self, model_dir: str):
        self._tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)


class FlintStats(ctypes.Structure):
    _fields_ = [
        ("load_s", ctypes.c_double),
        ("prefill_s", ctypes.c_double),
        ("decode_s", ctypes.c_double),
        ("prompt_tokens", ctypes.c_uint32),
        ("generated_tokens", ctypes.c_uint32),
        ("verify_rounds", ctypes.c_uint32),
        ("accepted_drafts", ctypes.c_uint32),
        ("kv_bytes_per_seat", ctypes.c_uint64),
        ("swa_kv_bytes_per_seat", ctypes.c_uint64),
        ("full_kv_bytes_per_seat", ctypes.c_uint64),
    ]


def bind_lib(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.flint_engine_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
    lib.flint_engine_create.restype = ctypes.c_void_p
    lib.flint_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.flint_engine_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(FlintStats)]
    lib.flint_engine_reset_seat.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.flint_engine_prefill.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
    ]
    lib.flint_engine_prefill.restype = ctypes.c_int
    lib.flint_engine_step_greedy.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float),
    ]
    lib.flint_engine_step_greedy.restype = ctypes.c_int
    lib.flint_engine_generate_plain.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(FlintStats),
    ]
    lib.flint_engine_generate_plain.restype = ctypes.c_int
    lib.flint_engine_generate_dflash.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(FlintStats),
    ]
    lib.flint_engine_generate_dflash.restype = ctypes.c_int
    lib.flint_engine_generate_concurrent.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(FlintStats),
    ]
    lib.flint_engine_generate_concurrent.restype = ctypes.c_int
    if hasattr(lib, "flint_engine_set_verify_m"):
        lib.flint_engine_set_verify_m.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    return lib


def get_nfs_calls() -> int:
    try:
        out = subprocess.check_output(["nfsstat", "-c"], text=True, stderr=subprocess.DEVNULL)
        lines = out.splitlines()
        for i, line in enumerate(lines):
            if "calls" in line and i + 1 < len(lines):
                parts = lines[i + 1].split()
                if parts and parts[0].isdigit():
                    return int(parts[0])
    except Exception:
        pass
    return 0


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fmt_chat(user_msg: str, system_msg: Optional[str] = None, think: bool = False) -> str:
    s = "<|begin_of_text|>"
    if system_msg:
        s += f"<|system|>\n{system_msg}<|end_of_text|>\n"
    s += f"<|user|>\n{user_msg}<|end_of_text|>\n<|assistant|>\n"
    if think:
        s += "<think>\n"
    return s


# 20 distinct realistic tool-calling prompts using Flint's native XML+JSON schema format
TOOL_CATALOG = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "search_files", "description": "Search files matching a glob pattern", "parameters": {"type": "object", "properties": {"directory": {"type": "string"}, "pattern": {"type": "string"}}, "required": ["directory", "pattern"]}}},
    {"type": "function", "function": {"name": "run_sql", "description": "Execute a read-only SQL query", "parameters": {"type": "object", "properties": {"database": {"type": "string"}, "query": {"type": "string"}}, "required": ["database", "query"]}}},
    {"type": "function", "function": {"name": "create_ticket", "description": "Create an issue ticket", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]}, "assignee": {"type": "string"}}, "required": ["title", "priority"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert money between currencies", "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}}, "required": ["amount", "from_currency", "to_currency"]}}},
    {"type": "function", "function": {"name": "schedule_meeting", "description": "Schedule a calendar meeting", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "date": {"type": "string"}, "duration_minutes": {"type": "integer"}}, "required": ["title", "date", "duration_minutes"]}}},
    {"type": "function", "function": {"name": "http_get", "description": "Fetch an HTTP URL", "parameters": {"type": "object", "properties": {"url": {"type": "string"}, "timeout_sec": {"type": "integer"}}, "required": ["url"]}}},
    {"type": "function", "function": {"name": "calculate_mortgage", "description": "Compute monthly mortgage payment", "parameters": {"type": "object", "properties": {"principal": {"type": "number"}, "annual_rate": {"type": "number"}, "years": {"type": "integer"}}, "required": ["principal", "annual_rate", "years"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a slice of a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "send_email", "description": "Send an email message", "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"]}}},
]

TOOL_CASES: List[Tuple[str, str, List[str]]] = [
    ("What is the weather in Tokyo in celsius?", "get_weather", ["city"]),
    ("Check the temperature in Austin, TX in fahrenheit.", "get_weather", ["city"]),
    ("Find all *.cu files inside /workspace/flint-sioq.", "search_files", ["directory", "pattern"]),
    ("Search for *.py files under /var/app/src.", "search_files", ["directory", "pattern"]),
    ("Query the analytics database for the top 5 users by spend.", "run_sql", ["database", "query"]),
    ("Run a query on inventory DB to count items where stock = 0.", "run_sql", ["database", "query"]),
    ("Open a critical ticket titled 'CUDA OOM on 256K prefill' assigned to alice.", "create_ticket", ["title", "priority"]),
    ("File a low priority bug ticket titled 'Typo in README'.", "create_ticket", ["title", "priority"]),
    ("Convert 250 USD to EUR.", "convert_currency", ["amount", "from_currency", "to_currency"]),
    ("How much is 15000 JPY in GBP?", "convert_currency", ["amount", "from_currency", "to_currency"]),
    ("Schedule a 45-minute meeting titled 'Kernel Review' on 2026-12-10.", "schedule_meeting", ["title", "date", "duration_minutes"]),
    ("Book a 30-minute 'Sprint Sync' meeting for 2026-12-15.", "schedule_meeting", ["title", "date", "duration_minutes"]),
    ("Fetch https://api.example.com/v1/status with a 10 second timeout.", "http_get", ["url"]),
    ("Make an HTTP GET request to https://health.internal/metrics.", "http_get", ["url"]),
    ("Calculate the monthly payment on a $400000 mortgage at 6.5% over 30 years.", "calculate_mortgage", ["principal", "annual_rate", "years"]),
    ("Compute mortgage payment for principal 250000, rate 5.25, 15 years.", "calculate_mortgage", ["principal", "annual_rate", "years"]),
    ("Read lines 1 to 50 of /etc/hosts.", "read_file", ["path"]),
    ("Inspect /workspace/config.json starting at line 10 to line 40.", "read_file", ["path"]),
    ("Email ops@example.com with subject 'Deploy Complete' and body 'v1.1 is live'.", "send_email", ["to", "subject", "body"]),
    ("Send an email to bob@corp.io, subject 'Lunch', body 'Noon at cafe?'.", "send_email", ["to", "subject", "body"]),
]

TOOL_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools. When a user request requires a tool, "
    "respond ONLY with a tool call in the exact format:\n"
    "<tool_call>function_name<arg_key>param1</arg_key><arg_value>value1</arg_value></tool_call>\n\n"
    "Available tools:\n<tools>\n"
    + "\n".join(json.dumps(t) for t in TOOL_CATALOG)
    + "\n</tools>"
)

_TC_RE = re.compile(r"<tool_call>\s*([A-Za-z_][A-Za-z0-9_]*)\s*(.*?)\s*</tool_call>", re.DOTALL)
_KV_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)


def parse_flint_tool_call(text: str) -> Optional[Tuple[str, Dict[str, str]]]:
    m = _TC_RE.search(text)
    if not m:
        # Fallback: check JSON tool_call {"name": ..., "arguments": ...}
        jm = re.search(r"\{.*\}", text, re.DOTALL)
        if jm:
            try:
                obj = json.loads(jm.group(0))
                if isinstance(obj, dict) and "name" in obj and isinstance(obj.get("arguments"), dict):
                    return str(obj["name"]), {str(k): str(v) for k, v in obj["arguments"].items()}
            except Exception:
                pass
        return None
    fn = m.group(1).strip()
    body = m.group(2)
    args = {k.strip(): v.strip() for k, v in _KV_RE.findall(body)}
    return fn, args


def generate_text(lib, eng, tok, prompt: str, max_new: int = 256, dflash: bool = False, seat: int = 0) -> Tuple[str, List[int], FlintStats]:
    ids = tok.encode(prompt, add_special_tokens=False)
    arr = (ctypes.c_uint32 * len(ids))(*ids)
    out = (ctypes.c_uint32 * max_new)()
    st = FlintStats()
    if dflash:
        rc = lib.flint_engine_generate_dflash(eng, seat, arr, len(ids), max_new, 1, out, ctypes.byref(st))
    else:
        rc = lib.flint_engine_generate_plain(eng, seat, arr, len(ids), max_new, 1, out, ctypes.byref(st))
    if rc < 0:
        raise RuntimeError(f"generate failed rc={rc}")
    toks = [int(out[i]) for i in range(st.generated_tokens)]
    text = tok.decode(toks, skip_special_tokens=False)
    return text, toks, st


def run_suite(args):
    lib = bind_lib(args.lib)
    tok = SimpleTok(args.model)
    nfs_before = get_nfs_calls()

    results: Dict[str, Any] = {
        "lib": args.lib,
        "lib_sha256": sha256_file(args.lib),
        "model": args.model,
        "dflash": args.dflash,
        "mode": args.mode,
        "nfs_calls_before": nfs_before,
    }
    manifest_p = Path(args.model) / "sioq_manifest.json"
    if manifest_p.exists():
        results["manifest"] = json.loads(manifest_p.read_text())

    if args.mode == "main":
        eng = lib.flint_engine_create(
            args.model.encode(),
            args.dflash.encode() if args.dflash else None,
            32768, 4, 1,
        )
        if not eng:
            raise RuntimeError("flint_engine_create failed")
        if hasattr(lib, "flint_engine_set_verify_m"):
            lib.flint_engine_set_verify_m(eng, args.verify_m)

        info = FlintStats()
        lib.flint_engine_get_info(eng, ctypes.byref(info))
        results["load_s"] = round(info.load_s, 3)
        results["kv_32k_mib_per_seat"] = round(info.kv_bytes_per_seat / 1048576.0, 2)
        results["swa_kv_mib_per_seat"] = round(info.swa_kv_bytes_per_seat / 1048576.0, 2)
        results["full_kv_32k_mib_per_seat"] = round(info.full_kv_bytes_per_seat / 1048576.0, 2)
        print(f"[INIT] load={info.load_s:.3f}s | KV/seat={results['kv_32k_mib_per_seat']} MiB (SWA={results['swa_kv_mib_per_seat']}, Full={results['full_kv_32k_mib_per_seat']})", flush=True)

        # ---- Gate 1: Parity vs saved PyTorch FP32 reference (if provided) ----
        if args.ref_logits and Path(args.ref_logits).exists():
            ref = np.load(args.ref_logits)
            prompt_ref = fmt_chat("What is 17 * 23? Explain briefly.", think=False)
            ids_ref = tok.encode(prompt_ref, add_special_tokens=False)
            logits_m1 = np.zeros(ref.shape[0], dtype=np.float32)
            lib.flint_engine_reset_seat(eng, 0)
            for t in ids_ref:
                a1 = (ctypes.c_uint32 * 1)(t)
                lib.flint_engine_prefill(eng, 0, a1, 1, 0, logits_m1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            logits_pp = np.zeros(ref.shape[0], dtype=np.float32)
            lib.flint_engine_reset_seat(eng, 0)
            arr_r = (ctypes.c_uint32 * len(ids_ref))(*ids_ref)
            lib.flint_engine_prefill(eng, 0, arr_r, len(ids_ref), 0, logits_pp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

            def metrics(a, b):
                d = np.abs(a - b)
                cos = float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (np.linalg.norm(a.astype(np.float64)) * np.linalg.norm(b.astype(np.float64))))
                # Exact FP64 full-vocab KL(a || b)
                a64 = a.astype(np.float64) - np.max(a)
                b64 = b.astype(np.float64) - np.max(b)
                log_p = a64 - np.log(np.sum(np.exp(a64)))
                log_q = b64 - np.log(np.sum(np.exp(b64)))
                kl = float(np.sum(np.exp(log_p) * (log_p - log_q)))
                t5a = np.argsort(-a)[:5].tolist()
                t5b = np.argsort(-b)[:5].tolist()
                return {
                    "max_abs_err": round(float(d.max()), 6),
                    "rmse": round(float(np.sqrt(np.mean(d * d))), 6),
                    "cosine_sim": round(cos, 8),
                    "kl_f64": round(kl, 6),
                    "top1_match": t5a[0] == t5b[0],
                    "top5_match": t5a == t5b,
                    "ref_top5": t5a,
                    "got_top5": t5b,
                }

            results["parity_m1_vs_fp32_ref"] = metrics(ref, logits_m1)
            results["parity_pp_vs_fp32_ref"] = metrics(ref, logits_pp)
            print("[GATE 1 PARITY] M=1:", results["parity_m1_vs_fp32_ref"], flush=True)
            print("[GATE 1 PARITY] PP :", results["parity_pp_vs_fp32_ref"], flush=True)

        # ---- Warm-up (discarded; captures plain + adaptive VM=3..8 CUDA graphs) ----
        warm_p = fmt_chat("Hello, say hi in 5 words.")
        generate_text(lib, eng, tok, warm_p, max_new=16, dflash=False)
        if args.dflash:
            if hasattr(lib, "flint_engine_set_verify_m") and args.verify_m == 0:
                for vm in (3, 4, 5, 6, 7, 8):
                    lib.flint_engine_set_verify_m(eng, vm)
                    generate_text(lib, eng, tok, warm_p, max_new=16, dflash=True)
                lib.flint_engine_set_verify_m(eng, 0)
            else:
                generate_text(lib, eng, tok, warm_p, max_new=16, dflash=True)

        # ---- Gate 2 & 4: Alternating A/B Decode (plain vs Flint-DFlash2) ----
        ab_prompts = [
            ("code_dataclass", fmt_chat("Write a Python dataclass UserProfile with fields id, username, email, roles, created_at and a to_json() method.")),
            ("code_lru", fmt_chat("Write a clean Python implementation of an LRU cache with O(1) get and put methods, including docstrings and edge case handling.", think=True)),
            ("json_schema", fmt_chat("Generate a valid JSON OpenAPI 3.0 schema for a REST endpoint POST /v1/orders with fields order_id, customer_id, items (array of sku, qty, price_cents), and total_cents.")),
            ("code_quicksort", fmt_chat("Write a Python function quicksort(arr) with docstring and unit tests.", think=True)),
            ("code_edit_recall", fmt_chat(
                "Update the Python class below by adding a `clear(self) -> None` method and keeping all existing methods unchanged:\n\n"
                "```python\n"
                "class RingBuffer:\n"
                "    def __init__(self, capacity: int) -> None:\n"
                "        self._capacity = capacity\n"
                "        self._buf = [None] * capacity\n"
                "        self._head = 0\n"
                "        self._size = 0\n\n"
                "    def push(self, item) -> None:\n"
                "        idx = (self._head + self._size) % self._capacity\n"
                "        if self._size == self._capacity:\n"
                "            self._head = (self._head + 1) % self._capacity\n"
                "        else:\n"
                "            self._size += 1\n"
                "        self._buf[idx] = item\n\n"
                "    def pop(self):\n"
                "        if self._size == 0:\n"
                "            raise IndexError('empty')\n"
                "        val = self._buf[self._head]\n"
                "        self._buf[self._head] = None\n"
                "        self._head = (self._head + 1) % self._capacity\n"
                "        self._size -= 1\n"
                "        return val\n"
                "```\nReturn the complete updated class."
            )),
        ]
        ab_rows = []
        for pname, ptxt in ab_prompts:
            # Alternating A/B: plain, dflash2, dflash2, plain
            arm_order = ["plain", "dflash2", "dflash2", "plain"] if args.dflash else ["plain", "plain"]
            plain_tps, df_tps, df_acc, df_step, df_msrd = [], [], [], [], []
            ref_toks = None
            parity_mismatches = 0
            parity_checked = 0
            for arm in arm_order:
                _, toks, st = generate_text(lib, eng, tok, ptxt, max_new=256, dflash=(arm == "dflash2"))
                tps = (st.generated_tokens - 1) / max(1e-9, st.decode_s)
                if arm == "plain":
                    plain_tps.append(tps)
                    if ref_toks is None:
                        ref_toks = toks
                else:
                    df_tps.append(tps)
                    acc = st.accepted_drafts / max(1, st.verify_rounds)
                    df_acc.append(acc)
                    df_step.append(acc + 1.0)
                    df_msrd.append(1000.0 * st.decode_s / max(1, st.verify_rounds))
                    if ref_toks is not None and parity_checked == 0:
                        n_cmp = min(len(ref_toks), len(toks))
                        parity_mismatches = sum(1 for i in range(n_cmp) if ref_toks[i] != toks[i])
                        first_diff = next((i for i in range(n_cmp) if ref_toks[i] != toks[i]), -1)
                        parity_checked = n_cmp
            row = {
                "prompt": pname,
                "plain_tok_s": round(float(np.mean(plain_tps)), 1),
                "plain_runs": [round(x, 1) for x in plain_tps],
            }
            if df_tps:
                row.update({
                    "dflash2_tok_s": round(float(np.mean(df_tps)), 1),
                    "dflash2_runs": [round(x, 1) for x in df_tps],
                    "acc_per_round": round(float(np.mean(df_acc)), 2),
                    "mean_step": round(float(np.mean(df_step)), 2),
                    "ms_per_round": round(float(np.mean(df_msrd)), 2),
                    "speedup": round(float(np.mean(df_tps) / np.mean(plain_tps)), 3),
                    "parity_checked": parity_checked,
                    "parity_mismatches": parity_mismatches,
                    "first_diff": first_diff,
                })
            ab_rows.append(row)
            print("[A/B]", row, flush=True)
        results["ab_decode"] = ab_rows

        # ---- c=4 Concurrent (4 DISTINCT prompts!) ----
        c4_prompts = [ptxt for _, ptxt in ab_prompts[:4]]
        c4_ids = [tok.encode(p, add_special_tokens=False) for p in c4_prompts]
        c4_arrs = [(ctypes.c_uint32 * len(x))(*x) for x in c4_ids]
        p_ptrs = (ctypes.POINTER(ctypes.c_uint32) * 4)(*[ctypes.cast(a, ctypes.POINTER(ctypes.c_uint32)) for a in c4_arrs])
        p_lens = (ctypes.c_uint32 * 4)(*[len(x) for x in c4_ids])
        o_bufs = [(ctypes.c_uint32 * 128)() for _ in range(4)]
        o_ptrs = (ctypes.POINTER(ctypes.c_uint32) * 4)(*[ctypes.cast(b, ctypes.POINTER(ctypes.c_uint32)) for b in o_bufs])
        o_lens = (ctypes.c_uint32 * 4)()
        st_c4 = FlintStats()
        # Warmup c=4 graph
        lib.flint_engine_generate_concurrent(eng, 4, p_ptrs, p_lens, 16, 1, o_ptrs, o_lens, ctypes.byref(st_c4))
        lib.flint_engine_generate_concurrent(eng, 4, p_ptrs, p_lens, 128, 1, o_ptrs, o_lens, ctypes.byref(st_c4))
        c4_agg = (st_c4.generated_tokens - 4) / max(1e-9, st_c4.decode_s)
        results["c4_distinct_concurrent"] = {
            "generated_tokens": int(st_c4.generated_tokens),
            "decode_s": round(st_c4.decode_s, 3),
            "agg_tok_s": round(c4_agg, 1),
            "per_stream_tok_s": round(c4_agg / 4.0, 1),
        }
        print("[c=4 DISTINCT]", results["c4_distinct_concurrent"], flush=True)

        # ---- c=4 Concurrent (4 SHARED-DOMAIN prompts!) ----
        c4s_prompts = [ab_prompts[0][1]] * 4
        c4s_ids = [tok.encode(p, add_special_tokens=False) for p in c4s_prompts]
        c4s_arrs = [(ctypes.c_uint32 * len(x))(*x) for x in c4s_ids]
        ps_ptrs = (ctypes.POINTER(ctypes.c_uint32) * 4)(*[ctypes.cast(a, ctypes.POINTER(ctypes.c_uint32)) for a in c4s_arrs])
        ps_lens = (ctypes.c_uint32 * 4)(*[len(x) for x in c4s_ids])
        os_bufs = [(ctypes.c_uint32 * 128)() for _ in range(4)]
        os_ptrs = (ctypes.POINTER(ctypes.c_uint32) * 4)(*[ctypes.cast(b, ctypes.POINTER(ctypes.c_uint32)) for b in os_bufs])
        os_lens = (ctypes.c_uint32 * 4)()
        st_c4s = FlintStats()
        lib.flint_engine_generate_concurrent(eng, 4, ps_ptrs, ps_lens, 128, 1, os_ptrs, os_lens, ctypes.byref(st_c4s))
        c4s_agg = (st_c4s.generated_tokens - 4) / max(1e-9, st_c4s.decode_s)
        results["c4_shared_concurrent"] = {
            "generated_tokens": int(st_c4s.generated_tokens),
            "decode_s": round(st_c4s.decode_s, 3),
            "agg_tok_s": round(c4s_agg, 1),
            "per_stream_tok_s": round(c4s_agg / 4.0, 1),
        }
        print("[c=4 SHARED]", results["c4_shared_concurrent"], flush=True)

        # ---- Cold Prefill pp256 / pp2048 / pp8192 / pp32768 + Warm Prefix TTFT ----
        pp_res = {}
        for pp in (256, 2048, 8192, 32768):
            toks_pp = (ctypes.c_uint32 * pp)(*[1000 + (i % 5000) for i in range(pp)])
            lib.flint_engine_reset_seat(eng, 0)
            t0 = time.perf_counter()
            rc = lib.flint_engine_prefill(eng, 0, toks_pp, pp, 0, None)
            dt = time.perf_counter() - t0
            assert rc == 0
            pp_res[f"pp{pp}"] = {"sec": round(dt, 3), "tok_s": round(pp / dt, 1)}
            print(f"[PREFILL pp{pp}] {dt:.3f}s -> {pp/dt:.1f} tok/s", flush=True)

        # Warm prefix TTFT: prefill 2048 shared prefix once, then measure delta suffix (64 tokens)
        prefix_toks = (ctypes.c_uint32 * 2048)(*[1000 + (i % 5000) for i in range(2048)])
        suffix_toks = (ctypes.c_uint32 * 64)(*[6000 + i for i in range(64)])
        lib.flint_engine_reset_seat(eng, 0)
        lib.flint_engine_prefill(eng, 0, prefix_toks, 2048, 0, None)
        t0 = time.perf_counter()
        lib.flint_engine_prefill(eng, 0, suffix_toks, 64, 0, None)
        warm_ttft_ms = (time.perf_counter() - t0) * 1000.0
        pp_res["warm_prefix_2048_plus_64_ttft_ms"] = round(warm_ttft_ms, 2)
        results["prefill"] = pp_res
        print(f"[WARM PREFIX TTFT] 2048 cached + 64 new -> {warm_ttft_ms:.2f} ms", flush=True)

        # ---- Gate 3A: Arithmetic & Executable Python Coding Smoke Tests ----
        arith_cases = [
            ("What is 347 * 89? Give the exact integer answer.", "30883"),
            ("Solve for x: 7x - 19 = 100. Give the exact integer value of x.", "17"),
            ("What is 2^13 + 1234? Give the exact integer answer.", "9426"),
        ]
        arith_pass = 0
        arith_details = []
        for q, expected in arith_cases:
            txt, _, _ = generate_text(lib, eng, tok, fmt_chat(q), max_new=128, dflash=False)
            ok = expected in txt.replace(",", "")
            arith_pass += int(ok)
            arith_details.append({"q": q, "expected": expected, "pass": ok, "sample": txt[:160].replace("\n", " ")})
        results["arithmetic"] = {"passed": arith_pass, "total": len(arith_cases), "details": arith_details}
        print(f"[ARITHMETIC] {arith_pass}/{len(arith_cases)}", flush=True)

        code_prompt = fmt_chat(
            "Write ONLY a Python function `def merge_intervals(intervals):` that merges overlapping [start, end] intervals and returns them sorted. No explanation, just a python code block."
        )
        code_txt, _, _ = generate_text(lib, eng, tok, code_prompt, max_new=512, dflash=False)
        code_body = code_txt.split("</think>")[-1] if "</think>" in code_txt else code_txt
        m = re.search(r"```(?:python)?\s*(.*?)```", code_body, re.DOTALL)
        code_src = m.group(1) if m else code_body
        code_ok = False
        code_err = ""
        try:
            ns: Dict[str, Any] = {}
            exec(code_src, ns)
            fn = ns["merge_intervals"]
            assert fn([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
            assert fn([[1, 4], [4, 5]]) == [[1, 5]]
            assert fn([]) == []
            code_ok = True
        except Exception as e:
            code_err = str(e)
        results["coding_exec_smoke"] = {"pass": code_ok, "error": code_err, "code_preview": code_src[:240]}
        print(f"[CODING EXEC SMOKE] pass={code_ok} err={code_err!r}", flush=True)

        # ---- Gate 3B: 20-Prompt Tool-Calling Compliance Test ----
        tc_pass = 0
        tc_syntax_err = 0
        tc_details = []
        for idx, (u_msg, exp_fn, req_keys) in enumerate(TOOL_CASES):
            ptxt = fmt_chat(u_msg, system_msg=TOOL_SYSTEM_PROMPT, think=False)
            txt, _, _ = generate_text(lib, eng, tok, ptxt, max_new=256, dflash=False)
            parsed = parse_flint_tool_call(txt)
            if parsed is None:
                tc_syntax_err += 1
                ok = False
                got_fn, got_args = None, {}
            else:
                got_fn, got_args = parsed
                ok = (got_fn == exp_fn) and all(k in got_args and len(got_args[k]) > 0 for k in req_keys)
            tc_pass += int(ok)
            tc_details.append({"id": idx + 1, "expected_fn": exp_fn, "got_fn": got_fn, "got_args": got_args, "pass": ok, "raw": txt[:140].replace("\n", " ")})
        results["tool_calling_20"] = {
            "passed": tc_pass,
            "total": len(TOOL_CASES),
            "syntax_errors": tc_syntax_err,
            "pass_rate_pct": round(100.0 * tc_pass / len(TOOL_CASES), 1),
            "details": tc_details,
        }
        print(f"[TOOL CALLING] {tc_pass}/{len(TOOL_CASES)} passed | syntax_errors={tc_syntax_err}", flush=True)

        lib.flint_engine_destroy(eng)

    elif args.mode == "needle256k":
        eng = lib.flint_engine_create(args.model.encode(), None, 262144, 1, 1)
        if not eng:
            raise RuntimeError("flint_engine_create(262144) failed")
        info = FlintStats()
        lib.flint_engine_get_info(eng, ctypes.byref(info))
        results["load_s"] = round(info.load_s, 3)
        results["kv_256k_mib"] = round(info.kv_bytes_per_seat / 1048576.0, 2)
        results["swa_kv_256k_mib"] = round(info.swa_kv_bytes_per_seat / 1048576.0, 2)
        results["full_kv_256k_mib"] = round(info.full_kv_bytes_per_seat / 1048576.0, 2)
        print(f"[256K INIT] load={info.load_s:.3f}s | KV={results['kv_256k_mib']} MiB (SWA={results['swa_kv_256k_mib']}, Full={results['full_kv_256k_mib']})", flush=True)

        # Warmup M=1 CUDA graph on a tiny prompt before timing 250K needles
        w_ids = tok.encode("<|begin_of_text|><|user|>\nHi<|end_of_text|>\n<|assistant|>\n", add_special_tokens=False)
        w_arr = (ctypes.c_uint32 * len(w_ids))(*w_ids)
        w_out = (ctypes.c_uint32 * 8)()
        w_st = FlintStats()
        lib.flint_engine_generate_plain(eng, 0, w_arr, len(w_ids), 8, 1, w_out, ctypes.byref(w_st))

        # Build varied prose filler (~250K tokens, leaving room for question & answer within 262144)
        base_para = (
            "The quarterly infrastructure review noted steady improvements in storage latency, "
            "power efficiency, and thermal management across regional clusters. Engineers documented "
            "routine maintenance windows, fiber optic inspections, and telemetry calibration procedures "
            "without reporting any service disruptions or anomalous packet loss during peak traffic.\n"
        )
        para_ids = tok.encode(base_para, add_special_tokens=False)
        target_ctx = args.needle_ctx  # default 250000 (proves true 256K SWA-513 + 14 Full NoPE!)

        needles = [
            (0.10, "ORBIT-7429-COBALT"),
            (0.50, "ZEPHYR-3815-QUARTZ"),
            (0.90, "FALCON-9064-AMBER"),
        ]
        needle_rows = []
        for depth, secret in needles:
            header_ids = tok.encode(
                "<|begin_of_text|><|system|>\nYou are a precise assistant. Read the long document carefully and answer the final question using ONLY the exact code from the document.<|end_of_text|>\n<|user|>\nDocument:\n",
                add_special_tokens=False,
            )
            needle_ids = tok.encode(
                f"\nIMPORTANT RECORD: The secret vault authorization code is {secret}. Remember this exact code.\n",
                add_special_tokens=False,
            )
            tail_ids = tok.encode(
                "\nEnd of document.\nQuestion: What is the exact secret vault authorization code mentioned in the document? Reply with ONLY the code.<|end_of_text|>\n<|assistant|>\n",
                add_special_tokens=False,
            )
            filler_budget = target_ctx - len(header_ids) - len(needle_ids) - len(tail_ids)
            before_budget = int(filler_budget * depth)
            after_budget = filler_budget - before_budget

            def make_filler(n_toks: int) -> List[int]:
                reps = (n_toks + len(para_ids) - 1) // len(para_ids)
                return (para_ids * reps)[:n_toks]

            full_ids = header_ids + make_filler(before_budget) + needle_ids + make_filler(after_budget) + tail_ids
            arr = (ctypes.c_uint32 * len(full_ids))(*full_ids)
            out = (ctypes.c_uint32 * 48)()
            st = FlintStats()
            t0 = time.perf_counter()
            rc = lib.flint_engine_generate_plain(eng, 0, arr, len(full_ids), 48, 1, out, ctypes.byref(st))
            assert rc >= 0
            ans = tok.decode([int(out[i]) for i in range(st.generated_tokens)], skip_special_tokens=True).strip()
            ok = secret in ans
            row = {
                "depth_pct": int(depth * 100),
                "context_tokens": len(full_ids),
                "secret": secret,
                "answer": ans[:120],
                "pass": ok,
                "prefill_s": round(st.prefill_s, 2),
                "prefill_tok_s": round(len(full_ids) / max(1e-9, st.prefill_s), 1),
                "decode_tok_s": round((st.generated_tokens - 1) / max(1e-9, st.decode_s), 1) if st.generated_tokens > 1 else 0.0,
            }
            needle_rows.append(row)
            print(f"[256K NEEDLE {int(depth*100)}%] ctx={len(full_ids)} pass={ok} prefill={row['prefill_s']}s ({row['prefill_tok_s']} tok/s) ans={ans[:60]!r}", flush=True)
        results["needle_256k"] = {
            "passed": sum(1 for r in needle_rows if r["pass"]),
            "total": len(needle_rows),
            "rows": needle_rows,
        }
        # Measure sustained 64-token decode at 250K context (reusing the hot 250K KV from the 90% needle!)
        nxt = ctypes.c_uint32(int(out[max(0, st.generated_tokens - 1)]))
        t_s0 = time.perf_counter()
        for _ in range(64):
            lib.flint_engine_step_greedy(eng, 0, nxt.value, 0, ctypes.byref(nxt), None)
        t_sd = time.perf_counter() - t_s0
        results["decode_250k_sustained_64tok"] = {
            "decode_s": round(t_sd, 3),
            "tok_s": round(64.0 / max(1e-9, t_sd), 2),
            "ms_per_tok": round(1000.0 * t_sd / 64.0, 2),
        }
        print(f"[250K SUSTAINED DECODE] 64 toks in {t_sd:.3f}s -> {results['decode_250k_sustained_64tok']['tok_s']} tok/s ({results['decode_250k_sustained_64tok']['ms_per_tok']} ms/tok)", flush=True)
        lib.flint_engine_destroy(eng)

    nfs_after = get_nfs_calls()
    results["nfs_calls_after"] = nfs_after
    results["nfs_calls_delta"] = nfs_after - nfs_before

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2))
    print("\n=== SUMMARY JSON ===")
    print(json.dumps(results, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dflash", default=None)
    ap.add_argument("--ref-logits", default=None)
    ap.add_argument("--verify-m", type=int, default=0, help="0 = adaptive verify_m in {3..6} (default)")
    ap.add_argument("--mode", choices=["main", "needle256k"], default="main")
    ap.add_argument("--needle-ctx", type=int, default=250000)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    run_suite(args)


if __name__ == "__main__":
    main()
