#!/usr/bin/env python3
"""
OpenAI-Compatible HTTP Server backed by Native SiOQ CUDA/HIP Flint 1.1 Engine (libflint_sioq.so).
Supports /v1/chat/completions, /v1/completions, /v1/models, /health with Flint-DFlash2 drafting.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional

from tokenizers import Tokenizer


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


class FlintRuntime:
    def __init__(self, lib_path: str, model_dir: str, dflash_dir: Optional[str],
                 max_ctx: int = 32768, max_seats: int = 4, use_graphs: int = 1,
                 kv_cache_dir: Optional[str] = None, tp_size: int = 1):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.flint_engine_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
        self.lib.flint_engine_create.restype = ctypes.c_void_p
        if hasattr(self.lib, "flint_engine_create_tp"):
            self.lib.flint_engine_create_tp.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            self.lib.flint_engine_create_tp.restype = ctypes.c_void_p
        self.lib.flint_engine_destroy.argtypes = [ctypes.c_void_p]
        self.lib.flint_engine_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(FlintStats)]
        if hasattr(self.lib, "flint_engine_set_verify_m"):
            self.lib.flint_engine_set_verify_m.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if hasattr(self.lib, "flint_engine_kv_save"):
            self.lib.flint_engine_kv_save.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
                ctypes.c_uint32, ctypes.c_char_p, ctypes.POINTER(ctypes.c_double)
            ]
            self.lib.flint_engine_kv_save.restype = ctypes.c_int
            self.lib.flint_engine_kv_load.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
                ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double)
            ]
            self.lib.flint_engine_kv_load.restype = ctypes.c_int
        self.lib.flint_engine_generate_plain.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(FlintStats)
        ]
        self.lib.flint_engine_generate_plain.restype = ctypes.c_int
        self.lib.flint_engine_generate_dflash.argtypes = self.lib.flint_engine_generate_plain.argtypes
        self.lib.flint_engine_generate_dflash.restype = ctypes.c_int

        self.tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.use_dflash = bool(dflash_dir)
        self.tp_size = int(tp_size)
        self.kv_cache_dir = kv_cache_dir or os.environ.get("FLINT_KV_CACHE_DIR") or None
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
        self.lock = threading.Lock()
        self.metrics_lock = threading.Lock()
        self.max_ctx = max_ctx
        self.requests_running = 0
        self.requests_waiting = 0
        self.prompt_tokens_total = 0
        self.generation_tokens_total = 0
        self.mtp_accepted_total = 0
        self.mtp_drafted_total = 0
        self.decode_seconds_sum = 0.0
        self.requests_5xx = 0
        self.last_prompt_tokens = 0
        self.kv_cache_hits = 0
        self.kv_cache_misses = 0
        self.info = FlintStats()
        self.lib.flint_engine_get_info(self.eng, ctypes.byref(self.info))
        # Pre-capture plain + adaptive VM=3..8 CUDA graphs at startup (0 stall on first live request!)
        if use_graphs:
            self._warm_graphs()

    def _warm_graphs(self):
        warm_ids = self.tok.encode("<|user|>Hello<|assistant|>").ids
        in_arr = (ctypes.c_uint32 * len(warm_ids))(*warm_ids)
        out_arr = (ctypes.c_uint32 * 8)()
        st = FlintStats()
        self.lib.flint_engine_generate_plain(self.eng, 0, in_arr, len(warm_ids), 4, 1, out_arr, ctypes.byref(st))
        if self.use_dflash and hasattr(self.lib, "flint_engine_set_verify_m"):
            for vm in (3, 4, 5, 6, 7, 8):
                self.lib.flint_engine_set_verify_m(self.eng, vm)
                self.lib.flint_engine_generate_dflash(self.eng, 0, in_arr, len(warm_ids), 8, 1, out_arr, ctypes.byref(st))
            self.lib.flint_engine_set_verify_m(self.eng, 0)

    def render_metrics(self) -> str:
        with self.metrics_lock:
            kv_ratio = min(1.0, self.last_prompt_tokens / max(1, self.max_ctx)) if self.requests_running > 0 else 0.0
            lines = [
                f"tensorfold:requests_running {self.requests_running}",
                f"tensorfold:requests_waiting {self.requests_waiting}",
                f"tensorfold:kv_cache_usage_ratio {kv_ratio:.6f}",
                f"tensorfold:prompt_tokens_total {self.prompt_tokens_total}",
                f"tensorfold:generation_tokens_total {self.generation_tokens_total}",
                f"tensorfold:mtp_accepted_total {self.mtp_accepted_total}",
                f"tensorfold:mtp_drafted_total {self.mtp_drafted_total}",
                f"tensorfold:request_decode_seconds_sum {self.decode_seconds_sum:.6f}",
                f"tensorfold:kv_prefix_cache_hits_total {self.kv_cache_hits}",
                f"tensorfold:kv_prefix_cache_misses_total {self.kv_cache_misses}",
                f'tensorfold:requests_total{{status="500"}} {self.requests_5xx}',
            ]
        return "\n".join(lines) + "\n"

    def format_chat(self, messages: List[dict]) -> str:
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                parts.append(f"<|system|>{content}")
            elif role == "developer":
                parts.append(f"<|developer|>{content}")
            elif role == "user":
                parts.append(f"<|user|>{content}")
            elif role == "assistant":
                parts.append(f"<|assistant|>{content}")
            elif role == "tool":
                parts.append(f"<|observation|><tool_response>{content}</tool_response>")
        parts.append("<|assistant|>")
        return "".join(parts)

    def generate(self, prompt_text: str, max_tokens: int = 256, draft: Optional[bool] = None):
        enc = self.tok.encode(prompt_text)
        ids = enc.ids
        n_prompt = len(ids)
        in_arr = (ctypes.c_uint32 * n_prompt)(*ids)
        out_arr = (ctypes.c_uint32 * max_tokens)()
        st = FlintStats()
        use_df = self.use_dflash if draft is None else (draft and self.use_dflash)
        with self.metrics_lock:
            self.requests_waiting += 1
        try:
            with self.lock:
                with self.metrics_lock:
                    self.requests_waiting = max(0, self.requests_waiting - 1)
                    self.requests_running += 1
                    self.last_prompt_tokens = n_prompt
                n_gen = -1
                try:
                    fn = self.lib.flint_engine_generate_dflash if use_df else self.lib.flint_engine_generate_plain
                    n_gen = fn(self.eng, 0, in_arr, n_prompt, max_tokens, 1, out_arr, ctypes.byref(st))
                finally:
                    with self.metrics_lock:
                        self.requests_running = max(0, self.requests_running - 1)
                        if n_gen >= 0:
                            self.prompt_tokens_total += int(st.prompt_tokens)
                            self.generation_tokens_total += int(st.generated_tokens)
                            self.mtp_accepted_total += int(st.accepted_drafts)
                            self.mtp_drafted_total += int(st.verify_rounds) * 4 if use_df else 0
                            self.decode_seconds_sum += float(st.decode_s)
                        else:
                            self.requests_5xx += 1
        except Exception:
            with self.metrics_lock:
                self.requests_waiting = max(0, self.requests_waiting - 1)
                self.requests_5xx += 1
            raise
        if n_gen < 0:
            raise RuntimeError("generation failed")
        out_ids = [out_arr[i] for i in range(n_gen)]
        text = self.tok.decode(out_ids, skip_special_tokens=True)
        return text, out_ids, st

    def close(self):
        if self.eng:
            self.lib.flint_engine_destroy(self.eng)
            self.eng = None


def make_handler(rt: FlintRuntime, model_name: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._json(200, {"status": "ok", "model": model_name, "tp": rt.tp_size, "load_s": round(rt.info.load_s, 3)})
            elif self.path == "/metrics":
                body = rt.render_metrics().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            elif self.path.startswith("/v1/sioq/switch/cost"):
                from urllib.parse import urlparse, parse_qs
                q = parse_qs(urlparse(self.path).query)
                req_model = (q.get("model") or [model_name])[0]
                is_resident = (req_model == model_name or req_model in model_name or model_name in req_model)
                with rt.metrics_lock:
                    inflight = rt.requests_running + rt.requests_waiting
                self._json(200, {
                    "resident": is_resident,
                    "active_model": model_name,
                    "requested_model": req_model,
                    "est_switch_ms": 0 if is_resident else 60000,
                    "inflight": inflight,
                    "queued": rt.requests_waiting,
                    "engine": "flint_sioq_cuda",
                })
            elif self.path == "/v1/sioq/switch/stats":
                with rt.metrics_lock:
                    inflight = rt.requests_running
                    queued = rt.requests_waiting
                self._json(200, {
                    "active_model": model_name,
                    "engine": "flint_sioq_cuda",
                    "tp": rt.tp_size,
                    "load_s": round(rt.info.load_s, 3),
                    "inflight": inflight,
                    "queued": queued,
                    "kv_cache_hits": rt.kv_cache_hits,
                    "kv_cache_misses": rt.kv_cache_misses,
                })
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            max_tokens = int(req.get("max_tokens", req.get("max_completion_tokens", 256)))
            draft_arg = req.get("draft", None)
            draft_opt = None if draft_arg is None else bool(draft_arg)
            if self.path == "/v1/chat/completions":
                prompt = rt.format_chat(req.get("messages", []))
                text, out_ids, st = rt.generate(prompt, max_tokens=max_tokens, draft=draft_opt)
                fin = "length" if len(out_ids) >= max_tokens and (not out_ids or out_ids[-1] not in (150001, 150003, 150005, 150018)) else "stop"
                self._json(200, {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": fin}],
                    "usage": {
                        "prompt_tokens": int(st.prompt_tokens),
                        "completion_tokens": int(st.generated_tokens),
                        "total_tokens": int(st.prompt_tokens + st.generated_tokens),
                    },
                    "timings": {
                        "prefill_s": round(st.prefill_s, 4),
                        "decode_s": round(st.decode_s, 4),
                        "decode_tps": round(max(1, st.generated_tokens - 1) / max(1e-6, st.decode_s), 2),
                        "verify_rounds": int(st.verify_rounds),
                        "accepted_drafts": int(st.accepted_drafts),
                    },
                })
            elif self.path == "/v1/completions":
                prompt = req.get("prompt", "")
                text, out_ids, st = rt.generate(prompt, max_tokens=max_tokens, draft=draft_opt)
                fin = "length" if len(out_ids) >= max_tokens and (not out_ids or out_ids[-1] not in (150001, 150003, 150005, 150018)) else "stop"
                self._json(200, {
                    "id": f"cmpl-{uuid.uuid4().hex[:12]}",
                    "object": "text_completion",
                    "created": int(time.time()),
                    "model": model_name,
                    "choices": [{"index": 0, "text": text, "finish_reason": fin}],
                    "usage": {
                        "prompt_tokens": int(st.prompt_tokens),
                        "completion_tokens": int(st.generated_tokens),
                        "total_tokens": int(st.prompt_tokens + st.generated_tokens),
                    },
                })
            else:
                self._json(404, {"error": "not found"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dflash", default=None)
    ap.add_argument("--model-name", default="RecursiveSI/flint-v1.1-sioq")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--seats", type=int, default=4)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--kv-cache-dir", default=None)
    args = ap.parse_args()

    rt = FlintRuntime(args.lib, args.model, args.dflash, args.ctx, args.seats, 1, args.kv_cache_dir, tp_size=args.tp)
    print(f"[flint_openai_server] Serving {args.model_name} on http://{args.host}:{args.port} "
          f"(tp={rt.tp_size}, load={rt.info.load_s:.2f}s, dflash={rt.use_dflash})", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(rt, args.model_name))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        rt.close()


if __name__ == "__main__":
    main()
