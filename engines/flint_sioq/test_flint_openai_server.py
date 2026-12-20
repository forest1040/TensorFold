#!/usr/bin/env python3
"""Unit & end-to-end HTTP tests for Stage 5 flint_openai_server.py upgrades."""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import random
import socket
import sys
import threading
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flint_openai_server as srv  # noqa: E402


# ---------------------------------------------------------------------------
# Pure-Python byte/token mock tokenizer (round-trips arbitrary UTF-8 cleanly)
# ---------------------------------------------------------------------------

@dataclass
class _MockEnc:
    ids: List[int]


class ByteTokenizer:
    """Lossless byte-level tokenizer supporting split multi-byte UTF-8 streaming tests."""

    def encode(self, text: str) -> _MockEnc:
        return _MockEnc(ids=list(text.encode("utf-8")))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raw = bytes(int(x) for x in ids if 0 <= int(x) < 256)
        return raw.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Mock backends (batching, streaming, prefix-reuse, cancel-aware, serialized)
# ---------------------------------------------------------------------------

class MockFlintBackend:
    def __init__(
        self,
        responder: Optional[Callable[[List[int], srv.SamplingParams], str]] = None,
        *,
        supports_batching: bool = True,
        supports_streaming: bool = True,
        chunk_size: int = 3,
        step_delay_s: float = 0.0,
        reuse_matched_prefix: bool = False,
        dflash: bool = False,
    ):
        self.tok = ByteTokenizer()
        self.responder = responder or (lambda pids, sp: "hello world")
        self.supports_batching = supports_batching
        self.supports_streaming = supports_streaming
        self.chunk_size = max(1, int(chunk_size))
        self.step_delay_s = step_delay_s
        self.reuse_matched_prefix = reuse_matched_prefix
        self.use_dflash = dflash
        self.engine_name = "flint_sioq_mock"
        self.info = srv.FlintStats()
        self.info.load_s = 0.123
        self.kv_abi_hash = 12345
        self.tokenizer_hash = 67890

        self.lock = threading.Lock()
        self.last_sampling: Optional[srv.SamplingParams] = None
        self.last_prefix_lookup: Optional[srv.PrefixCacheLookup] = None
        self.batch_calls: List[int] = []
        self.single_calls: int = 0
        self.cancel_observed = threading.Event()
        self.tokens_emitted_before_cancel = 0

    def _make_stats(self, n_prompt: int, n_gen: int, decode_s: float = 0.01) -> srv.FlintStats:
        st = srv.FlintStats()
        st.load_s = self.info.load_s
        st.prefill_s = 0.005
        st.decode_s = decode_s
        st.prompt_tokens = n_prompt
        st.generated_tokens = n_gen
        st.verify_rounds = 1 if self.use_dflash else 0
        st.accepted_drafts = 2 if self.use_dflash else 0
        return st

    def _reused(self, prefix_lookup: Optional[srv.PrefixCacheLookup]) -> int:
        if self.reuse_matched_prefix and prefix_lookup is not None and prefix_lookup.hit:
            return int(prefix_lookup.matched_tokens)
        return 0

    def generate(
        self,
        prompt_ids: List[int],
        sampling: srv.SamplingParams,
        draft: Optional[bool] = None,
        prefix_lookup: Optional[srv.PrefixCacheLookup] = None,
        eos_token_ids: Tuple[int, ...] = srv.DEFAULT_EOS_TOKEN_IDS,
    ) -> Tuple[List[int], srv.FlintStats, int]:
        with self.lock:
            self.single_calls += 1
            self.last_sampling = sampling
            self.last_prefix_lookup = prefix_lookup
        text = self.responder(prompt_ids, sampling)
        out_ids = self.tok.encode(text).ids[: sampling.max_tokens]
        return out_ids, self._make_stats(len(prompt_ids), len(out_ids)), self._reused(prefix_lookup)

    def generate_stream(
        self,
        prompt_ids: List[int],
        sampling: srv.SamplingParams,
        draft: Optional[bool] = None,
        prefix_lookup: Optional[srv.PrefixCacheLookup] = None,
        eos_token_ids: Tuple[int, ...] = srv.DEFAULT_EOS_TOKEN_IDS,
        on_token: Optional[Callable[[int], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[List[int], srv.FlintStats, int]:
        with self.lock:
            self.single_calls += 1
            self.last_sampling = sampling
            self.last_prefix_lookup = prefix_lookup
        text = self.responder(prompt_ids, sampling)
        all_ids = self.tok.encode(text).ids[: sampling.max_tokens]
        out_ids: List[int] = []
        t0 = time.monotonic()
        for tid in all_ids:
            if cancel_event is not None and cancel_event.is_set():
                self.tokens_emitted_before_cancel = len(out_ids)
                self.cancel_observed.set()
                break
            out_ids.append(tid)
            if on_token is not None:
                on_token(tid)
            if self.step_delay_s > 0:
                time.sleep(self.step_delay_s)
        dt = max(1e-4, time.monotonic() - t0)
        return out_ids, self._make_stats(len(prompt_ids), len(out_ids), decode_s=dt), self._reused(prefix_lookup)

    def generate_batch(
        self,
        reqs: List[srv._ScheduledRequest],
        eos_token_ids: Tuple[int, ...] = srv.DEFAULT_EOS_TOKEN_IDS,
    ) -> List[Tuple[List[int], srv.FlintStats, int]]:
        with self.lock:
            self.batch_calls.append(len(reqs))
            self.last_sampling = reqs[-1].sampling
            self.last_prefix_lookup = reqs[-1].prefix_lookup
        if self.step_delay_s > 0:
            time.sleep(self.step_delay_s)
        out = []
        for r in reqs:
            text = self.responder(r.prompt_ids, r.sampling)
            out_ids = self.tok.encode(text).ids[: r.sampling.max_tokens]
            out.append((out_ids, self._make_stats(len(r.prompt_ids), len(out_ids)), self._reused(r.prefix_lookup)))
        return out

    def close(self) -> None:
        pass


class _LiveServer:
    def __init__(self, backend: Any, **rt_kwargs):
        self.backend = backend
        self.rt = srv.FlintRuntime(
            backend=backend,
            tokenizer=ByteTokenizer(),
            max_ctx=4096,
            max_seats=4,
            **rt_kwargs,
        )
        self.httpd = srv.ReusableThreadingHTTPServer(
            ("127.0.0.1", 0),
            srv.make_handler(self.rt, "RecursiveSI/flint-v1.1-test"),
        )
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def request(self, method: str, path: str, body: Optional[Any] = None, raw_body: Optional[bytes] = None) -> Tuple[int, Dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            headers = {}
            payload = None
            if raw_body is not None:
                payload = raw_body
                headers["Content-Type"] = "application/json"
            elif body is not None:
                payload = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, dict(resp.getheaders()), data
        finally:
            conn.close()

    def post_sse(self, path: str, body: Dict[str, Any]) -> Tuple[int, Dict[str, str], List[str]]:
        status, headers, data = self.request("POST", path, body=body)
        lines = [ln for ln in data.decode("utf-8").splitlines() if ln.startswith("data: ")]
        events = [ln[6:] for ln in lines]
        return status, headers, events

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3.0)
        self.rt.close()


# ---------------------------------------------------------------------------
# 1. Tool-call parser tests
# ---------------------------------------------------------------------------

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "metric": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ping_status",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class TestToolCallParser(unittest.TestCase):
    def test_flint_native_xml_single_with_schema(self):
        raw = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value><arg_key>metric</arg_key><arg_value>true</arg_value></tool_call>"
        content, calls = srv.parse_tool_calls(raw, tools=WEATHER_TOOLS)
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        tc = calls[0]
        self.assertTrue(tc["id"].startswith("call_"))
        self.assertEqual(tc["type"], "function")
        self.assertEqual(tc["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"city": "Tokyo", "days": 3, "metric": True})

    def test_multiple_tool_calls_mixed_variants(self):
        raw = (
            "Checking both now.\n"
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>\n"
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Berlin", "days": 2}}</tool_call>\n'
            "<tool_call><function=get_weather><parameter=city>Rome</parameter><parameter=days>5</parameter></function></tool_call>"
        )
        content, calls = srv.parse_tool_calls(raw, tools=WEATHER_TOOLS)
        self.assertEqual(content, "Checking both now.")
        self.assertEqual(len(calls), 3)
        cities = [json.loads(c["function"]["arguments"])["city"] for c in calls]
        self.assertEqual(cities, ["Paris", "Berlin", "Rome"])
        self.assertEqual(len({c["id"] for c in calls}), 3)

    def test_json_stringified_arguments(self):
        raw = '<tool_call>{"id": "call_abc", "name": "get_weather", "arguments": "{\\"city\\": \\"Austin\\"}"}</tool_call>'
        content, calls = srv.parse_tool_calls(raw)
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["id"], "call_abc")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Austin"})

    def test_no_arg_declared_vs_undeclared_prose(self):
        _, declared = srv.parse_tool_calls("<tool_call>ping_status</tool_call>", tools=WEATHER_TOOLS)
        self.assertEqual(len(declared), 1)
        self.assertEqual(declared[0]["function"]["name"], "ping_status")
        self.assertEqual(json.loads(declared[0]["function"]["arguments"]), {})

        text, undeclared = srv.parse_tool_calls("Example <tool_call>syntax</tool_call> here.", tools=WEATHER_TOOLS)
        self.assertEqual(undeclared, [])
        self.assertEqual(text, "Example <tool_call>syntax</tool_call> here.")

    def test_prose_quotes_inline_code_and_fences_ignored(self):
        raw = (
            'Do not emit "<tool_call>" literally.\n'
            "Inline example: `<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"X\"}}</tool_call>`.\n"
            "```xml\n"
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Y"}}</tool_call>\n'
            "```\n"
            "~~~text\n"
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Z</arg_value></tool_call>\n"
            "~~~"
        )
        content, calls = srv.parse_tool_calls(raw, tools=WEATHER_TOOLS)
        self.assertEqual(calls, [])
        self.assertEqual(content, raw)

    def test_malformed_json_and_unclosed_tag_safe(self):
        raw = (
            '<tool_call>{"name": "get_weather", "arguments": {broken</tool_call> '
            "<tool_call>unclosed tag"
        )
        content, calls = srv.parse_tool_calls(raw, tools=WEATHER_TOOLS)
        self.assertEqual(calls, [])
        self.assertEqual(content, raw)

    def test_prose_quoted_before_real_tool_call(self):
        raw = 'Use "<tool_call>" tags: <tool_call>{"name": "get_weather", "arguments": {"city": "Oslo"}}</tool_call>'
        content, calls = srv.parse_tool_calls(raw, tools=WEATHER_TOOLS)
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Oslo"})
        self.assertIn('"<tool_call>"', content)


# ---------------------------------------------------------------------------
# 2. Thinking & chat template tests
# ---------------------------------------------------------------------------

class TestThinkingAndChatFormat(unittest.TestCase):
    def test_enable_thinking_resolution_precedence(self):
        self.assertFalse(srv.resolve_enable_thinking({"chat_template_kwargs": {"enable_thinking": False}, "enable_thinking": True}, default=True))
        self.assertTrue(srv.resolve_enable_thinking({"chat_template_kwargs": {"enable_thinking": True}, "enable_thinking": False}, default=False))
        self.assertFalse(srv.resolve_enable_thinking({"enable_thinking": False}, default=True))
        self.assertTrue(srv.resolve_enable_thinking({}, default=True))
        self.assertFalse(srv.resolve_enable_thinking({}, default=False))
        with self.assertRaises(srv.BadRequestError):
            srv.resolve_enable_thinking({"chat_template_kwargs": {"enable_thinking": "no"}})

    def test_format_chat_thinking_and_tools(self):
        msgs = [{"role": "user", "content": "Weather?"}]
        p_on, opened_on = srv.format_flint_chat(msgs, tools=WEATHER_TOOLS, enable_thinking=True)
        p_off, opened_off = srv.format_flint_chat(msgs, tools=WEATHER_TOOLS, enable_thinking=False)
        self.assertFalse(opened_on)
        self.assertFalse(opened_off)
        self.assertTrue(p_on.startswith("<|system|>\n"))
        self.assertIn("<tools>", p_on)
        self.assertTrue(p_on.endswith("<|assistant|>"))
        self.assertTrue(p_off.endswith("<|assistant|><think>\n</think>\n"))
        self.assertNotIn("<think>", p_on)

    def test_split_thinking_implicit_and_disabled(self):
        r, c = srv.split_thinking_and_content("step 1\nstep 2</think>\nFinal answer.", enable_thinking=True, prompt_opened_think=True)
        self.assertEqual(r, "step 1\nstep 2")
        self.assertEqual(c, "Final answer.")

        r_off, c_off = srv.split_thinking_and_content("<think>secret</think>\n\nPlain answer.", enable_thinking=False, prompt_opened_think=False)
        self.assertIsNone(r_off)
        self.assertEqual(c_off, "Plain answer.")

        r_trunc, c_trunc = srv.split_thinking_and_content("still thinking...", enable_thinking=True, prompt_opened_think=True)
        self.assertEqual(r_trunc, "still thinking...")
        self.assertEqual(c_trunc, "")

        r_trunc_off, c_trunc_off = srv.split_thinking_and_content("<think>discard me", enable_thinking=False, prompt_opened_think=False)
        self.assertIsNone(r_trunc_off)
        self.assertEqual(c_trunc_off, "")


# ---------------------------------------------------------------------------
# 3. Sampling params & host sampler tests
# ---------------------------------------------------------------------------

class TestSamplingParams(unittest.TestCase):
    def test_parse_valid_and_precedence(self):
        sp = srv.parse_sampling_params({
            "max_tokens": 50,
            "max_completion_tokens": 80,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "min_p": 0.05,
            "stop": ["END", "", "STOP"],
            "seed": 42,
            "presence_penalty": 0.2,
            "frequency_penalty": 0.3,
            "repetition_penalty": 1.1,
        }, max_ctx=512)
        self.assertEqual(sp.max_tokens, 80)
        self.assertAlmostEqual(sp.temperature, 0.7)
        self.assertAlmostEqual(sp.top_p, 0.9)
        self.assertEqual(sp.top_k, 40)
        self.assertAlmostEqual(sp.min_p, 0.05)
        self.assertEqual(sp.stop, ("END", "STOP"))
        self.assertEqual(sp.seed, 42)
        self.assertAlmostEqual(sp.presence_penalty, 0.2)
        self.assertAlmostEqual(sp.frequency_penalty, 0.3)
        self.assertAlmostEqual(sp.repetition_penalty, 1.1)
        self.assertFalse(sp.is_greedy)

    def test_parse_clamps_max_tokens_and_rejects_invalid(self):
        sp = srv.parse_sampling_params({"max_tokens": 99999, "stop": "DONE"}, max_ctx=128)
        self.assertEqual(sp.max_tokens, 128)
        self.assertEqual(sp.stop, ("DONE",))

        bad_cases = [
            {"temperature": -0.1},
            {"temperature": 2.5},
            {"temperature": float("nan")},
            {"top_p": 0.0},
            {"top_p": 1.5},
            {"top_k": -1},
            {"min_p": 1.1},
            {"repetition_penalty": 0.0},
            {"presence_penalty": 3.0},
            {"frequency_penalty": -2.5},
            {"max_tokens": 0},
            {"stop": ["a"] * 17},
            {"seed": "abc"},
        ]
        for case in bad_cases:
            with self.assertRaises(srv.BadRequestError, msg=f"Should reject {case}"):
                srv.parse_sampling_params(case, max_ctx=128)

    def test_host_logits_sampler(self):
        logits = [0.1, 5.0, 2.0, -1.0]
        self.assertEqual(srv.sample_token_from_logits(logits, srv.SamplingParams(temperature=0.0)), 1)
        self.assertEqual(srv.sample_token_from_logits(logits, srv.SamplingParams(temperature=1.0, top_k=1)), 1)

        # Repetition + presence penalty pushes down token 1 so token 2 wins
        pen_sp = srv.SamplingParams(temperature=0.0, repetition_penalty=3.0, presence_penalty=1.0)
        self.assertEqual(srv.sample_token_from_logits(logits, pen_sp, token_counts={1: 2}), 2)

        # Seed determinism
        sp_stoch = srv.SamplingParams(temperature=0.9, top_p=0.95, top_k=4, min_p=0.05)
        seq_a = [srv.sample_token_from_logits([1.0, 1.2, 1.1, 0.9], sp_stoch, rng=random.Random(7)) for _ in range(10)]
        seq_b = [srv.sample_token_from_logits([1.0, 1.2, 1.1, 0.9], sp_stoch, rng=random.Random(7)) for _ in range(10)]
        self.assertEqual(seq_a, seq_b)


# ---------------------------------------------------------------------------
# 4. KV prefix cache tests
# ---------------------------------------------------------------------------

class TestKVPrefixCache(unittest.TestCase):
    def test_lcp_hit_miss_namespace_and_lru(self):
        cache = srv.KVPrefixCache(max_entries=2, min_prefix_tokens=4)
        p1 = [1, 2, 3, 4, 5, 6, 7, 8]
        p2 = [1, 2, 3, 4, 5, 6, 99, 100]
        short = [1, 2, 3, 50]

        m0 = cache.lookup(p1, namespace="ns1")
        self.assertFalse(m0.hit)
        cache.record(p1, namespace="ns1")

        h1 = cache.lookup(p2, namespace="ns1")
        self.assertTrue(h1.hit)
        self.assertEqual(h1.matched_tokens, 6)

        # Different namespace or prompt_cache_key isolates entries
        self.assertFalse(cache.lookup(p2, namespace="ns2").hit)
        self.assertFalse(cache.lookup(p2, namespace="ns1", extra_key="tenant-b").hit)
        # Below min_prefix_tokens is a miss
        self.assertFalse(cache.lookup(short, namespace="ns1").hit)

        # Fill past max_entries=2 -> oldest evicted
        cache.record([10, 11, 12, 13, 14], namespace="ns1")
        cache.record([20, 21, 22, 23, 24], namespace="ns1")
        self.assertEqual(cache.stats()["entries"], 2)
        self.assertFalse(cache.lookup(p1, namespace="ns1").hit)


# ---------------------------------------------------------------------------
# 5. End-to-end HTTP server tests
# ---------------------------------------------------------------------------

class TestFlintOpenAIServerHTTP(unittest.TestCase):
    def test_health_models_metrics_errors(self):
        be = MockFlintBackend(dflash=True)
        live = _LiveServer(be)
        try:
            st, _, raw = live.request("GET", "/health")
            self.assertEqual(st, 200)
            h = json.loads(raw)
            self.assertEqual(h["status"], "ok")
            self.assertTrue(h["dflash"])
            self.assertTrue(h["streaming"])
            self.assertTrue(h["batching"])

            st, _, raw = live.request("GET", "/v1/models")
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw)["data"][0]["id"], "RecursiveSI/flint-v1.1-test")

            st, _, raw = live.request("GET", "/metrics")
            self.assertEqual(st, 200)
            self.assertIn(b"tensorfold:kv_prefix_cache_hits_total", raw)

            st, _, raw = live.request("GET", "/nonexistent")
            self.assertEqual(st, 404)

            st, _, raw = live.request("POST", "/v1/chat/completions", raw_body=b"{not json")
            self.assertEqual(st, 400)
            self.assertEqual(json.loads(raw)["error"]["type"], "invalid_request_error")

            st, _, raw = live.request("POST", "/v1/chat/completions", body={"messages": [], "temperature": 9.9})
            self.assertEqual(st, 400)
            self.assertEqual(json.loads(raw)["error"]["param"], "temperature")
        finally:
            live.close()

    def test_chat_sync_thinking_and_tool_calls(self):
        seen_prompts: List[str] = []
        tok = ByteTokenizer()

        def responder(pids: List[int], sp: srv.SamplingParams) -> str:
            prompt = tok.decode(pids)
            seen_prompts.append(prompt)
            if "TOOL_TEST" in prompt:
                return (
                    '<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>'
                    '<tool_call>get_weather<arg_key>city</arg_key><arg_value>Osaka</arg_value></tool_call>'
                )
            if prompt.endswith("<|assistant|>"):
                return "<think>let me think</think>\n42"
            return "<think>ignored</think>\n42"

        live = _LiveServer(MockFlintBackend(responder=responder))
        try:
            # Default enable_thinking=True
            st, _, raw = live.request("POST", "/v1/chat/completions", body={
                "messages": [{"role": "user", "content": "Meaning?"}],
                "max_tokens": 64,
            })
            self.assertEqual(st, 200)
            msg = json.loads(raw)["choices"][0]["message"]
            self.assertEqual(msg["reasoning_content"], "let me think")
            self.assertEqual(msg["content"], "42")

            # enable_thinking=False via chat_template_kwargs
            st, _, raw = live.request("POST", "/v1/chat/completions", body={
                "messages": [{"role": "user", "content": "Meaning?"}],
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": 64,
            })
            self.assertEqual(st, 200)
            msg = json.loads(raw)["choices"][0]["message"]
            self.assertNotIn("reasoning_content", msg)
            self.assertEqual(msg["content"], "42")
            self.assertFalse(seen_prompts[-1].endswith("<think>\n"))

            # Multiple tool calls
            st, _, raw = live.request("POST", "/v1/chat/completions", body={
                "messages": [{"role": "user", "content": "TOOL_TEST"}],
                "tools": WEATHER_TOOLS,
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": 256,
            })
            self.assertEqual(st, 200)
            ch = json.loads(raw)["choices"][0]
            self.assertEqual(ch["finish_reason"], "tool_calls")
            self.assertIsNone(ch["message"]["content"])
            self.assertEqual(len(ch["message"]["tool_calls"]), 2)
            self.assertEqual(
                [json.loads(tc["function"]["arguments"])["city"] for tc in ch["message"]["tool_calls"]],
                ["Tokyo", "Osaka"],
            )
        finally:
            live.close()

    def test_chat_sse_streaming_thinking_tools_utf8_stop_and_usage(self):
        tok = ByteTokenizer()

        def responder(pids: List[int], sp: srv.SamplingParams) -> str:
            prompt = tok.decode(pids)
            if "TOOL_STREAM" in prompt:
                return (
                    'Ref "<tool_call>" first. '
                    '<tool_call>get_weather<arg_key>city</arg_key><arg_value>Kyoto</arg_value></tool_call>'
                )
            if "UTF8_STOP" in prompt:
                return "café 🚀 STOP_HERE ignored"
            if prompt.endswith("<|assistant|>"):
                return "<think>plan A</think>\nResult!"
            return "<think>skip</think>\n\nResult!"

        be = MockFlintBackend(responder=responder, reuse_matched_prefix=True)
        live = _LiveServer(be, kv_prefix_min_tokens=8)
        try:
            # 1. Thinking enabled streaming + include_usage
            st, hdrs, evs = live.post_sse("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Stream think test please"}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 64,
            })
            self.assertEqual(st, 200)
            self.assertIn("text/event-stream", hdrs.get("Content-Type", ""))
            self.assertEqual(evs[-1], "[DONE]")
            objs = [json.loads(e) for e in evs[:-1]]
            reasoning = "".join(o["choices"][0]["delta"].get("reasoning_content", "") for o in objs if o["choices"])
            content = "".join(o["choices"][0]["delta"].get("content", "") for o in objs if o["choices"])
            self.assertEqual(reasoning, "plan A")
            self.assertEqual(content, "Result!")
            self.assertEqual(objs[-1]["choices"], [])
            self.assertIn("usage", objs[-1])

            # 2. Thinking disabled streaming (reuses prefix -> cached_tokens)
            _, _, evs2 = live.post_sse("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Stream think test please"}],
                "chat_template_kwargs": {"enable_thinking": False},
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 64,
            })
            objs2 = [json.loads(e) for e in evs2[:-1]]
            reasoning2 = "".join(o["choices"][0]["delta"].get("reasoning_content", "") for o in objs2 if o["choices"])
            content2 = "".join(o["choices"][0]["delta"].get("content", "") for o in objs2 if o["choices"])
            self.assertEqual(reasoning2, "")
            self.assertEqual(content2, "Result!")
            self.assertGreater(objs2[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

            # 3. Tool-call streaming + prose-quoted "<tool_call>" preserved
            _, _, evs3 = live.post_sse("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "TOOL_STREAM"}],
                "tools": WEATHER_TOOLS,
                "chat_template_kwargs": {"enable_thinking": False},
                "stream": True,
                "max_tokens": 256,
            })
            objs3 = [json.loads(e) for e in evs3[:-1]]
            content3 = "".join(o["choices"][0]["delta"].get("content", "") for o in objs3 if o["choices"])
            tc_deltas = [tc for o in objs3 if o["choices"] for tc in o["choices"][0]["delta"].get("tool_calls", [])]
            self.assertIn('"<tool_call>"', content3)
            self.assertNotIn("<arg_key>", content3)
            self.assertEqual(len(tc_deltas), 1)
            self.assertEqual(tc_deltas[0]["function"]["name"], "get_weather")
            self.assertEqual(json.loads(tc_deltas[0]["function"]["arguments"]), {"city": "Kyoto"})
            self.assertEqual(objs3[-1]["choices"][0]["finish_reason"], "tool_calls")

            # 4. Multi-byte UTF-8 + stop holdback streaming
            _, _, evs4 = live.post_sse("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "UTF8_STOP"}],
                "chat_template_kwargs": {"enable_thinking": False},
                "stop": ["STOP_HERE"],
                "stream": True,
                "max_tokens": 128,
            })
            objs4 = [json.loads(e) for e in evs4[:-1]]
            content4 = "".join(o["choices"][0]["delta"].get("content", "") for o in objs4 if o["choices"])
            self.assertEqual(content4, "café 🚀 ")
            self.assertNotIn("\ufffd", content4)
            self.assertEqual(objs4[-1]["choices"][0]["finish_reason"], "stop")
        finally:
            live.close()

    def test_completions_sync_and_stream_plus_sampling_forward(self):
        be = MockFlintBackend(responder=lambda pids, sp: "alpha beta STOP gamma")
        live = _LiveServer(be)
        try:
            st, _, raw = live.request("POST", "/v1/completions", body={
                "prompt": "Go: ",
                "max_tokens": 64,
                "temperature": 0.6,
                "top_p": 0.85,
                "top_k": 32,
                "min_p": 0.1,
                "seed": 99,
                "presence_penalty": 0.1,
                "frequency_penalty": 0.2,
                "repetition_penalty": 1.05,
                "stop": "STOP",
            })
            self.assertEqual(st, 200)
            data = json.loads(raw)
            self.assertEqual(data["choices"][0]["text"], "alpha beta ")
            self.assertEqual(data["choices"][0]["finish_reason"], "stop")
            self.assertIsNotNone(be.last_sampling)
            self.assertAlmostEqual(be.last_sampling.temperature, 0.6)
            self.assertEqual(be.last_sampling.top_k, 32)
            self.assertEqual(be.last_sampling.seed, 99)

            _, _, evs = live.post_sse("/v1/completions", {
                "prompt": "Go: ",
                "max_tokens": 64,
                "stop": ["STOP"],
                "stream": True,
                "stream_options": {"include_usage": True},
            })
            self.assertEqual(evs[-1], "[DONE]")
            objs = [json.loads(e) for e in evs[:-1]]
            txt = "".join(o["choices"][0]["text"] for o in objs if o["choices"])
            self.assertEqual(txt, "alpha beta ")
            self.assertIn("usage", objs[-1])
        finally:
            live.close()

    def test_client_disconnect_cancels_generation(self):
        be = MockFlintBackend(responder=lambda pids, sp: "x" * 200, step_delay_s=0.01)
        live = _LiveServer(be)
        try:
            s = socket.create_connection(("127.0.0.1", live.port), timeout=5)
            body = json.dumps({
                "messages": [{"role": "user", "content": "slow"}],
                "stream": True,
                "max_tokens": 200,
            }).encode("utf-8")
            req = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n"
                + body
            )
            s.sendall(req)
            # Read just enough to get headers + first SSE event, then drop socket
            _ = s.recv(512)
            s.close()
            self.assertTrue(be.cancel_observed.wait(timeout=3.0), "backend should observe disconnect cancellation")
            self.assertLess(be.tokens_emitted_before_cancel, 200)
        finally:
            live.close()

    def test_concurrent_http_microbatching(self):
        tok = ByteTokenizer()
        be = MockFlintBackend(
            responder=lambda pids, sp: f"reply:{tok.decode(pids).split('ID=')[-1].split('<')[0]}",
            supports_batching=True,
            step_delay_s=0.02,
        )
        live = _LiveServer(be, max_batch_size=4, batch_wait_ms=80.0)
        try:
            def send_one(idx: int) -> Tuple[int, str]:
                st, _, raw = live.request("POST", "/v1/chat/completions", body={
                    "messages": [{"role": "user", "content": f"ID={idx}"}],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 32,
                })
                return st, json.loads(raw)["choices"][0]["message"]["content"]

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(send_one, range(4)))
            self.assertEqual(results, [(200, f"reply:{i}") for i in range(4)])
            self.assertTrue(any(bsz >= 2 for bsz in be.batch_calls), f"expected micro-batching, got {be.batch_calls}")

            st, _, raw = live.request("GET", "/v1/sioq/switch/stats")
            self.assertEqual(st, 200)
            stats = json.loads(raw)
            self.assertGreaterEqual(stats["batches_total"], 1)
            self.assertGreaterEqual(stats["batched_requests_total"], 2)
        finally:
            live.close()

    def test_serialized_fallback_no_races(self):
        tok = ByteTokenizer()
        be = MockFlintBackend(
            responder=lambda pids, sp: f"ser:{tok.decode(pids).split('K=')[-1].split('<')[0]}",
            supports_batching=False,
            supports_streaming=False,
            step_delay_s=0.0,
        )
        live = _LiveServer(be, max_batch_size=4, batch_wait_ms=5.0)
        try:
            def send_one(idx: int) -> Tuple[int, str]:
                st, _, raw = live.request("POST", "/v1/chat/completions", body={
                    "messages": [{"role": "user", "content": f"K={idx}"}],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 32,
                })
                return st, json.loads(raw)["choices"][0]["message"]["content"]

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(send_one, range(4)))
            self.assertEqual(results, [(200, f"ser:{i}") for i in range(4)])
            self.assertEqual(be.batch_calls, [])
            self.assertEqual(be.single_calls, 4)
        finally:
            live.close()

    def test_kv_prefix_cache_metadata_and_reused_tokens(self):
        be = MockFlintBackend(responder=lambda pids, sp: "ok", reuse_matched_prefix=True)
        live = _LiveServer(be, kv_prefix_min_tokens=16)
        shared = "system context " * 10
        try:
            # First call: miss
            _, _, raw1 = live.request("POST", "/v1/chat/completions", body={
                "messages": [{"role": "system", "content": shared}, {"role": "user", "content": "q1"}],
                "max_tokens": 16,
            })
            u1 = json.loads(raw1)["usage"]
            self.assertNotIn("prompt_tokens_details", u1)

            # Second call with identical long prefix: hit
            _, _, raw2 = live.request("POST", "/v1/chat/completions", body={
                "messages": [{"role": "system", "content": shared}, {"role": "user", "content": "q2"}],
                "max_tokens": 16,
            })
            d2 = json.loads(raw2)
            self.assertGreater(d2["usage"]["prompt_tokens_details"]["cached_tokens"], 16)
            self.assertEqual(d2["timings"]["matched_prefix_tokens"], d2["timings"]["cached_tokens"])
            self.assertEqual(live.rt.kv_cache_hits, 1)
            self.assertEqual(live.rt.kv_cache_misses, 1)
        finally:
            live.close()


if __name__ == "__main__":
    unittest.main()
