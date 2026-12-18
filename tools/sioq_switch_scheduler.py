#!/usr/bin/env python3
"""
SiOQ-Switch: Bounded-Wait Utility-Maximizing Multi-Model Batching & Preemption Scheduler.

Sits in front of a single `tensorfold-native serve --allow-switch ...` node and turns it into
an elastic multi-model compute pool supporting three selectable policies for live A/B proof:
  - `fifo`          : Naive FIFO switching (switches immediately on model mismatch)
  - `sticky`        : Drain-until-empty sticky batching (no preemption, no SLA starvation guard)
  - `bw_umb`        : Full Bounded-Wait Utility-Maximizing Batching + c=4 wave coalescing +
                      asymmetric switch-cost matrix + dwell quantum + hysteresis +
                      hard SLA deadline guard + cooperative preemption + exact resume +
                      predictive WILLNEED prefetch!

Usage:
  python3 sioq_switch_scheduler.py --upstream http://127.0.0.1:18091 --port 18099 \
    --models-json '{"qwen9b": "/path/to/9b", "qwen27b": "/path/to/27b", "deepseek": "/path/to/ds"}' \
    --policy bw_umb --max-batch 4
"""

import argparse
import asyncio
import json
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import aiohttp
from aiohttp import web


SLA_DEFAULTS = {
    "interactive": {"value": 10.0, "alpha": 30.0, "deadline_s": 18.0, "preemptible": False},
    "agent":       {"value": 6.0,  "alpha": 12.0, "deadline_s": 45.0, "preemptible": True},
    "batch":       {"value": 3.0,  "alpha": 4.0,  "deadline_s": 120.0, "preemptible": True},
}


@dataclass
class PendingReq:
    req_id: str
    model_alias: str
    model_dir: str
    payload: dict
    sla_class: str
    arrive_ts: float
    est_service_s: float
    fut: asyncio.Future
    # Preemption / exact-resume state
    generated_text: str = ""
    generated_tokens: int = 0
    original_max_tokens: int = 128
    preempt_count: int = 0
    first_token_ts: Optional[float] = None
    done_ts: Optional[float] = None
    stream_queue: Optional[asyncio.Queue] = None
    is_stream: bool = False


class SiOQSwitchScheduler:
    def __init__(
        self,
        upstream: str,
        model_map: Dict[str, str],
        initial_model: str,
        policy: str = "bw_umb",
        max_batch: int = 4,
        coalesce_ms: float = 40.0,
        hysteresis: float = 0.15,
        aging_exp: float = 1.75,
        dwell_mult: float = 1.5,
        enable_preempt: bool = True,
        enable_prefetch: bool = True,
        default_switch_s: Optional[Dict[str, float]] = None,
    ):
        self.upstream = upstream.rstrip("/")
        self.model_map = model_map
        self.dir_to_alias = {v.rstrip("/"): k for k, v in model_map.items()}
        self.current_model = initial_model
        self.policy = policy
        self.max_batch = max_batch
        self.coalesce_ms = coalesce_ms
        self.hysteresis = hysteresis
        self.aging_exp = aging_exp
        self.dwell_mult = dwell_mult
        self.enable_preempt = enable_preempt
        self.enable_prefetch = enable_prefetch

        # Asymmetric online switch cost EWMA: (from_alias, to_alias) -> seconds
        self.default_switch_s = default_switch_s or {}
        self.switch_cost_s: Dict[Tuple[str, str], float] = {}
        self.last_switch_ts: float = time.monotonic()
        self.last_switch_cost_s: float = 0.0

        # Queues & active wave tracking
        self.queues: Dict[str, deque[PendingReq]] = {k: deque() for k in model_map}
        self.fifo_order: deque[PendingReq] = deque()
        self.active_reqs: Dict[str, PendingReq] = {}
        self.active_tasks: Dict[str, asyncio.Task] = {}
        self.switch_task: Optional[asyncio.Task] = None
        self.wakeup: Optional[asyncio.Event] = None
        self.preempt_requested: Optional[asyncio.Event] = None
        self.preempt_target: Optional[str] = None
        self.switching = False
        self.prefetched_for: Optional[str] = None
        self.session: Optional[aiohttp.ClientSession] = None

        # Metrics
        self.stats = {
            "policy": policy,
            "switches": 0,
            "switch_time_total_s": 0.0,
            "preemptions": 0,
            "resumes": 0,
            "prefetches": 0,
            "requests_completed": 0,
            "tokens_generated": 0,
            "switch_history": [],
            "completed_records": [],
        }
        self.start_ts = time.monotonic()

    def est_switch_s(self, src: str, dst: str) -> float:
        if src == dst:
            return 0.0
        if (src, dst) in self.switch_cost_s:
            return self.switch_cost_s[(src, dst)]
        return float(self.default_switch_s.get(dst, 6.0))

    def record_switch_s(self, src: str, dst: str, elapsed_s: float):
        prev = self.switch_cost_s.get((src, dst))
        self.switch_cost_s[(src, dst)] = elapsed_s if prev is None else (0.6 * elapsed_s + 0.4 * prev)

    def estimate_service_s(self, payload: dict) -> float:
        max_tok = int(payload.get("max_tokens") or 128)
        msgs = payload.get("messages") or []
        prompt_chars = sum(len(str(m.get("content", ""))) for m in msgs) + len(str(payload.get("prompt", "")))
        prompt_tok = max(16, prompt_chars // 4)
        return max(0.3, prompt_tok / 800.0 + max_tok / 45.0)

    def ensure_events(self):
        if self.wakeup is None:
            self.wakeup = asyncio.Event()
        if self.preempt_requested is None:
            self.preempt_requested = asyncio.Event()

    def enqueue(self, req: PendingReq):
        self.ensure_events()
        self.queues[req.model_alias].append(req)
        self.fifo_order.append(req)
        self.wakeup.set()
        # Check if urgent interactive preemption should trigger immediately
        if self.policy == "bw_umb" and self.enable_preempt and req.model_alias != self.current_model:
            self._maybe_trigger_preempt()

    def _has_queued(self) -> bool:
        return any(len(q) > 0 for q in self.queues.values())

    def _wave_utility(self, alias: str, now: float) -> Tuple[float, bool]:
        q = self.queues[alias]
        if not q:
            return (-1.0, False)
        wave = list(q)[: self.max_batch]
        c_sw = self.est_switch_s(self.current_model, alias)
        num = 0.0
        est_work = 0.0
        deadline_urgent = False
        for r in wave:
            cfg = SLA_DEFAULTS.get(r.sla_class, SLA_DEFAULTS["agent"])
            wait_s = max(0.0, now - r.arrive_ts)
            d_s = cfg["deadline_s"]
            num += cfg["value"] + cfg["alpha"] * ((wait_s / d_s) ** self.aging_exp)
            est_work = max(est_work, r.est_service_s)  # parallel wave takes max, not sum!
            if alias != self.current_model and wait_s >= max(1.0, d_s - c_sw):
                deadline_urgent = True
        denom = c_sw + max(0.25, est_work)
        return (num / denom, deadline_urgent)

    def _select_next_model(self) -> Optional[str]:
        now = time.monotonic()
        if self.policy == "fifo":
            while self.fifo_order:
                r = self.fifo_order[0]
                if r in self.queues[r.model_alias]:
                    return r.model_alias
                self.fifo_order.popleft()
            return None

        if self.policy == "sticky":
            if self.queues[self.current_model]:
                return self.current_model
            # Pick largest waiting queue
            best = max(self.queues.keys(), key=lambda m: (len(self.queues[m]), -self.est_switch_s(self.current_model, m)))
            return best if self.queues[best] else None

        # Full BW-UMB policy
        cur_u, _ = self._wave_utility(self.current_model, now)
        best_other = None
        best_other_u = -1.0
        urgent_other = None
        urgent_wait = -1.0

        for m in self.queues:
            if m == self.current_model or not self.queues[m]:
                continue
            u, urgent = self._wave_utility(m, now)
            if urgent:
                oldest_wait = now - self.queues[m][0].arrive_ts
                if oldest_wait > urgent_wait:
                    urgent_wait = oldest_wait
                    urgent_other = m
            if u > best_other_u:
                best_other_u = u
                best_other = m

        # Hard anti-starvation deadline guard overrides dwell & hysteresis
        if urgent_other is not None:
            return urgent_other

        # Minimum dwell quantum: amortize switch cost if current model still has work
        dwell_elapsed = now - self.last_switch_ts
        min_dwell = self.dwell_mult * self.last_switch_cost_s
        if self.queues[self.current_model]:
            if dwell_elapsed < min_dwell:
                return self.current_model
            if best_other is None or best_other_u <= cur_u * (1.0 + self.hysteresis):
                return self.current_model
            return best_other

        return best_other

    def _maybe_trigger_preempt(self):
        self.ensure_events()
        if self.switching or not self.active_reqs or self.preempt_requested.is_set():
            return
        # Only preempt if ALL currently running requests are preemptible (agent/batch)
        if not all(SLA_DEFAULTS.get(r.sla_class, SLA_DEFAULTS["agent"])["preemptible"] for r in self.active_reqs.values()):
            return
        now = time.monotonic()
        for m, q in self.queues.items():
            if m == self.current_model or not q:
                continue
            c_sw = self.est_switch_s(self.current_model, m)
            for r in q:
                cfg = SLA_DEFAULTS.get(r.sla_class, SLA_DEFAULTS["agent"])
                if r.sla_class == "interactive":
                    wait_s = now - r.arrive_ts
                    # Trigger cooperative preemption if interactive request cannot wait for active batch
                    rem_active = max(0.0, max((ar.est_service_s - (now - ar.arrive_ts)) for ar in self.active_reqs.values()))
                    # Preempt if active work would push interactive wait past 65% of SLA OR > 3s of remaining batch work while switching is cheap
                    if (wait_s + c_sw + rem_active > cfg["deadline_s"] * 0.65) or (rem_active > 2.5 and c_sw <= 5.0 and all(ar.sla_class == "batch" for ar in self.active_reqs.values())):
                        self.preempt_target = m
                        self.preempt_requested.set()
                        return

    async def _maybe_prefetch(self, target_alias: str):
        if not self.enable_prefetch or target_alias == self.current_model or self.prefetched_for == target_alias:
            return
        self.prefetched_for = target_alias
        target_dir = self.model_map[target_alias]
        try:
            async with self.session.post(
                f"{self.upstream}/v1/switch/prefetch",
                json={"model": target_dir, "max_gib": 64},
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                if resp.status == 200:
                    self.stats["prefetches"] += 1
        except Exception:
            pass

    async def _do_switch(self, target_alias: str, preempt: bool = False) -> dict:
        if target_alias == self.current_model:
            return {"skipped": True}
        self.switching = True
        src = self.current_model
        target_dir = self.model_map[target_alias]
        t0 = time.monotonic()
        try:
            async with self.session.post(
                f"{self.upstream}/v1/switch",
                json={"model": target_dir, "preempt": preempt},
                timeout=aiohttp.ClientTimeout(total=300),
            ) as resp:
                data = await resp.json()
                if resp.status != 200:
                    raise RuntimeError(f"switch {src}->{target_alias} failed ({resp.status}): {data}")
        finally:
            self.switching = False
        elapsed = time.monotonic() - t0
        self.record_switch_s(src, target_alias, elapsed)
        self.current_model = target_alias
        self.last_switch_ts = time.monotonic()
        self.last_switch_cost_s = elapsed
        self.prefetched_for = None
        self.stats["switches"] += 1
        self.stats["switch_time_total_s"] += elapsed
        rec = {
            "from": src,
            "to": target_alias,
            "elapsed_s": round(elapsed, 3),
            "preempt": preempt,
            "engine_timing": {k: data.get(k) for k in ("drain_ms", "unload_ms", "load_ms", "total_ms", "preempted") if k in data},
        }
        self.stats["switch_history"].append(rec)
        return rec

    def _build_upstream_payload(self, req: PendingReq) -> dict:
        p = dict(req.payload)
        p["stream"] = True
        # Preserve exact continuation if this request was preempted mid-generation!
        remaining = max(1, req.original_max_tokens - req.generated_tokens)
        p["max_tokens"] = remaining
        if req.generated_text:
            if "prompt" in p:
                p["prompt"] = str(p["prompt"]) + req.generated_text
            elif "messages" in p:
                msgs = list(p["messages"])
                # Append partial assistant turn for exact prefix continuation
                if msgs and msgs[-1].get("role") == "assistant":
                    msgs[-1] = {"role": "assistant", "content": str(msgs[-1].get("content", "")) + req.generated_text}
                else:
                    msgs.append({"role": "assistant", "content": req.generated_text})
                p["messages"] = msgs
                p["continue_final_message"] = True
        return p

    async def _run_single(self, req: PendingReq) -> str:
        """Runs one streaming request against upstream. Returns 'done' or 'preempted'."""
        endpoint = "/v1/completions" if "prompt" in req.payload else "/v1/chat/completions"
        payload = self._build_upstream_payload(req)
        got_stop = False
        finish_reason = None
        try:
            async with self.session.post(
                f"{self.upstream}{endpoint}",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=600),
            ) as resp:
                if resp.status != 200:
                    err_txt = await resp.text()
                    if self.preempt_requested.is_set():
                        return "preempted"
                    raise RuntimeError(f"upstream {resp.status}: {err_txt[:300]}")
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        got_stop = True
                        break
                    chunk = json.loads(body)
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    piece = ""
                    if "text" in c0 and c0["text"] is not None:
                        piece = c0["text"]
                    elif "delta" in c0 and c0["delta"]:
                        piece = (c0["delta"].get("content") or "") or (c0["delta"].get("reasoning_content") or "")
                    if piece:
                        if req.first_token_ts is None:
                            req.first_token_ts = time.monotonic()
                        req.generated_text += piece
                        req.generated_tokens += 1
                        if req.is_stream and req.stream_queue is not None:
                            await req.stream_queue.put(chunk)
                    if c0.get("finish_reason") is not None:
                        finish_reason = c0["finish_reason"]
        except (asyncio.CancelledError, aiohttp.ClientError):
            if self.preempt_requested.is_set() and req.generated_tokens < req.original_max_tokens:
                return "preempted"
            raise

        # If server cancelled us due to preempt=True, finish_reason is often None or 'cancelled'/'abort'
        if self.preempt_requested.is_set() and finish_reason not in ("stop", "length") and req.generated_tokens < req.original_max_tokens:
            return "preempted"
        if not got_stop and finish_reason is None and req.generated_tokens < req.original_max_tokens and self.preempt_requested.is_set():
            return "preempted"
        return "done"

    async def _execute_wave(self, alias: str, wave: List[PendingReq]):
        self.active_reqs = {r.req_id: r for r in wave}
        self.preempt_requested.clear()
        self.preempt_target = None

        async def run_one(r: PendingReq):
            return (r, await self._run_single(r))

        tasks = [asyncio.create_task(run_one(r)) for r in wave]
        self.active_tasks = {r.req_id: t for r, t in zip(wave, tasks)}

        # Monitor for urgent preemption while wave runs
        preempt_watch = asyncio.create_task(self._watch_preempt(wave))
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            preempt_watch.cancel()
            try:
                await preempt_watch
            except asyncio.CancelledError:
                pass
            # Never abandon an in-flight preemptive switch! Wait for it to finish cleanly so
            # self.current_model updates and we never trigger a 409 concurrent_switch.
            if self.switch_task is not None:
                try:
                    await self.switch_task
                finally:
                    self.switch_task = None
            self.active_reqs.clear()
            self.active_tasks.clear()

        for r, res in zip(wave, results):
            if isinstance(res, Exception):
                print(f"[sioq-switch] request {r.req_id} error: {res}", flush=True)
                if not r.fut.done():
                    r.fut.set_exception(res)
                continue
            r, status = res
            if status == "preempted":
                r.preempt_count += 1
                self.stats["preemptions"] += 1
                if r.is_stream and r.stream_queue is not None:
                    await r.stream_queue.put({"__keepalive__": True})
                # Put back at FRONT of its model queue so it resumes as soon as this model returns!
                self.queues[r.model_alias].appendleft(r)
            else:
                r.done_ts = time.monotonic()
                if r.preempt_count > 0:
                    self.stats["resumes"] += 1
                self.stats["requests_completed"] += 1
                self.stats["tokens_generated"] += r.generated_tokens
                ttft_s = (r.first_token_ts - r.arrive_ts) if r.first_token_ts else (r.done_ts - r.arrive_ts)
                total_s = r.done_ts - r.arrive_ts
                self.stats["completed_records"].append({
                    "id": r.req_id,
                    "model": r.model_alias,
                    "sla": r.sla_class,
                    "ttft_s": round(ttft_s, 3),
                    "total_s": round(total_s, 3),
                    "tokens": r.generated_tokens,
                    "preempts": r.preempt_count,
                })
                if r.is_stream and r.stream_queue is not None:
                    await r.stream_queue.put(None)
                if not r.fut.done():
                    r.fut.set_result(r)

    async def _watch_preempt(self, wave: List[PendingReq]):
        while True:
            await asyncio.sleep(0.2)
            if self.policy == "bw_umb" and self.enable_preempt:
                self._maybe_trigger_preempt()
            if self.preempt_requested.is_set() and self.preempt_target and self.switch_task is None:
                # Prefetch target shards + launch preemptive switch in a detached task so
                # _execute_wave's finally block awaits its completion instead of cancelling it!
                target = self.preempt_target
                await self._maybe_prefetch(target)
                self.switch_task = asyncio.create_task(self._do_switch(target, preempt=True))
                return

    async def loop(self):
        self.ensure_events()
        self.session = aiohttp.ClientSession()
        try:
            while True:
                if not self._has_queued():
                    self.wakeup.clear()
                    await self.wakeup.wait()
                    # Short micro-coalescing pause so bursts batch up to c=4
                    if self.policy in ("bw_umb", "sticky") and self.coalesce_ms > 0:
                        await asyncio.sleep(self.coalesce_ms / 1000.0)
                    continue

                target = self._select_next_model()
                if target is None:
                    continue

                if target != self.current_model:
                    await self._maybe_prefetch(target)
                    await self._do_switch(target, preempt=False)

                # Pop a wave up to max_batch (FIFO pops 1 if next item is a different model)
                wave: List[PendingReq] = []
                if self.policy == "fifo":
                    while self.fifo_order and len(wave) < self.max_batch:
                        head = self.fifo_order[0]
                        if head.model_alias != self.current_model:
                            break
                        self.fifo_order.popleft()
                        if head in self.queues[self.current_model]:
                            self.queues[self.current_model].remove(head)
                            wave.append(head)
                else:
                    q = self.queues[self.current_model]
                    while q and len(wave) < self.max_batch:
                        wave.append(q.popleft())

                if not wave:
                    continue

                # If another model is waiting and likely next, fire predictive WILLNEED prefetch while wave runs!
                if self.policy == "bw_umb" and self.enable_prefetch:
                    for m, q in self.queues.items():
                        if m != self.current_model and q:
                            asyncio.create_task(self._maybe_prefetch(m))
                            break

                await self._execute_wave(self.current_model, wave)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[sioq-switch] FATAL loop error: {e}", flush=True)
        finally:
            await self.session.close()


def build_app(sched: SiOQSwitchScheduler) -> web.Application:
    app = web.Application()
    req_counter = [0]

    async def handle_infer(request: web.Request):
        body = await request.json()
        alias = body.get("model")
        if alias not in sched.model_map:
            return web.json_response({"error": f"unknown model {alias}, expected one of {list(sched.model_map)}"}, status=400)
        sla = request.headers.get("X-SLA-Class", body.pop("sla_class", "agent"))
        is_stream = bool(body.get("stream", False))
        req_counter[0] += 1
        rid = f"sioq-{req_counter[0]}"
        fut = asyncio.get_event_loop().create_future()
        sq = asyncio.Queue() if is_stream else None
        req = PendingReq(
            req_id=rid,
            model_alias=alias,
            model_dir=sched.model_map[alias],
            payload=body,
            sla_class=sla,
            arrive_ts=time.monotonic(),
            est_service_s=sched.estimate_service_s(body),
            fut=fut,
            original_max_tokens=int(body.get("max_tokens") or 128),
            stream_queue=sq,
            is_stream=is_stream,
        )
        sched.enqueue(req)

        if is_stream:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
            await resp.prepare(request)
            while True:
                item = await sq.get()
                if item is None:
                    await resp.write(b"data: [DONE]\n\n")
                    break
                if item.get("__keepalive__"):
                    await resp.write(b": preempted-for-model-switch\n\n")
                else:
                    await resp.write(f"data: {json.dumps(item)}\n\n".encode("utf-8"))
            await resp.write_eof()
            return resp

        done_req: PendingReq = await fut
        if "prompt" in body:
            out = {
                "id": done_req.req_id,
                "object": "text_completion",
                "model": done_req.model_alias,
                "choices": [{"index": 0, "text": done_req.generated_text, "finish_reason": "stop"}],
                "usage": {"completion_tokens": done_req.generated_tokens},
                "sioq_meta": {"preempts": done_req.preempt_count, "sla": done_req.sla_class},
            }
        else:
            out = {
                "id": done_req.req_id,
                "object": "chat.completion",
                "model": done_req.model_alias,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": done_req.generated_text}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": done_req.generated_tokens},
                "sioq_meta": {"preempts": done_req.preempt_count, "sla": done_req.sla_class},
            }
        return web.json_response(out)

    async def handle_stats(request: web.Request):
        out = dict(sched.stats)
        out["current_model"] = sched.current_model
        out["uptime_s"] = round(time.monotonic() - sched.start_ts, 3)
        out["switch_cost_ewma_s"] = {f"{k[0]}->{k[1]}": round(v, 3) for k, v in sched.switch_cost_s.items()}
        return web.json_response(out)

    async def handle_reset_stats(request: web.Request):
        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        if "current_model" in body and body["current_model"] in sched.model_map:
            sched.current_model = body["current_model"]
        sched.stats["switches"] = 0
        sched.stats["switch_time_total_s"] = 0.0
        sched.stats["preemptions"] = 0
        sched.stats["resumes"] = 0
        sched.stats["prefetches"] = 0
        sched.stats["requests_completed"] = 0
        sched.stats["tokens_generated"] = 0
        sched.stats["switch_history"] = []
        sched.stats["completed_records"] = []
        sched.start_ts = time.monotonic()
        return web.json_response({"ok": True, "current_model": sched.current_model})

    app.router.add_post("/v1/chat/completions", handle_infer)
    app.router.add_post("/v1/completions", handle_infer)
    app.router.add_get("/v1/sioq/stats", handle_stats)
    app.router.add_post("/v1/sioq/reset", handle_reset_stats)

    async def on_startup(app):
        sched.ensure_events()
        app["sched_task"] = asyncio.create_task(sched.loop())

    async def on_cleanup(app):
        app["sched_task"].cancel()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--port", type=int, default=18099)
    ap.add_argument("--models-json", required=True)
    ap.add_argument("--initial-model", required=True)
    ap.add_argument("--policy", choices=["fifo", "sticky", "bw_umb"], default="bw_umb")
    ap.add_argument("--max-batch", type=int, default=4)
    ap.add_argument("--coalesce-ms", type=float, default=40.0)
    ap.add_argument("--no-preempt", action="store_true")
    ap.add_argument("--no-prefetch", action="store_true")
    args = ap.parse_args()

    model_map = json.loads(args.models_json)
    sched = SiOQSwitchScheduler(
        upstream=args.upstream,
        model_map=model_map,
        initial_model=args.initial_model,
        policy=args.policy,
        max_batch=args.max_batch,
        coalesce_ms=args.coalesce_ms,
        enable_preempt=not args.no_preempt,
        enable_prefetch=not args.no_prefetch,
    )
    web.run_app(build_app(sched), host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
