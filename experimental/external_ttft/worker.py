"""Observe a 100K external-KV TTFT request without changing cache policy.

Configuration: 128 GiB client pool, two passes of 13 singleton calls,
``enable_prefix_caching=False``, and NO prefix-cache clear. The first 13
requests of the original tput prompt-selection algorithm form one pass.
Preparation (reset prompts followed by the hit pool) is outside the TTFT.

EngineCore and its Executor workers fork from this module's process. Install the
read-only observers before creating LLM so both processes inherit them. No vLLM
task file or the original benchmark is modified. Existing output files are not
overwritten.
"""

# ruff: noqa: E402, I001
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import os as _os; sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "env", "runtime"))
import vllm_platform_override  # noqa: F401

from vllm import LLM, SamplingParams, TokensPrompt
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.worker.worker_base import WorkerBase

MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
PROMPT_SIZE = 102400
BLOCK_SIZE = 128
CACHE_GIB = 128
KV_BYTES_PER_TOKEN = 2 * 128 * 4 * 2 * 48
CACHE_TOKENS = (CACHE_GIB << 30) // KV_BYTES_PER_TOKEN
ITERATIONS = CACHE_TOKENS // PROMPT_SIZE
BLOCK_BYTES = BLOCK_SIZE * KV_BYTES_PER_TOKEN
FULL_BYTES = PROMPT_SIZE * KV_BYTES_PER_TOKEN
ORIGINAL_SHA256 = (
    "19780bfbe5c0094052e70e9bfa1af6ac63e97f84e283cafbf949058b8ee4a936"
)


def workload(percent):
    """Reproduce tput's selectors, restricted to the original TTFT count."""
    capacity = CACHE_TOKENS // PROMPT_SIZE
    pool_size = max(capacity, 1000 // 100) if percent == 100 else capacity
    hit_indexes = {int(i * 100 / percent) for i in range(percent)}
    assert len(hit_indexes) == percent
    selected = []
    rows = []
    hit_idx = 0
    for i in range(ITERATIONS):
        if i % 100 in hit_indexes:
            pool_index = hit_idx
            selected.append((0, pool_index + 3))
            hit_idx = (hit_idx + 1) % pool_size
        else:
            pool_index = None
            selected.append((1, i + 3))
        rows.append(
            {
                "input_index": i,
                "nominal_hit": pool_index is not None,
                "pool_index": pool_index,
                "original_ttft_iteration": i,
                "signature": list(selected[-1]),
            }
        )
    hit_prompts = [prompt((0, i + 3)) for i in range(pool_size)]
    reset = [prompt((2, i + 3)) for i in range(capacity)]
    return reset, hit_prompts, [prompt(s) for s in selected], rows


def prompt(signature):
    kind, repeated = signature
    return TokensPrompt(prompt_token_ids=[kind] + [repeated] * (PROMPT_SIZE - 1))


class NativeAudit:
    """Every transfer is the exact result consumed by native get_finished()."""

    def __init__(self, trace_path, backend, track_all=False):
        self.track_all = track_all
        self.trace = Path(trace_path).open("x", buffering=1)
        self.backend = backend
        self.phase = "startup"
        self.requests = {}
        self.rows = {}
        self.target_keys = {}
        self.loads = {}
        self.stores = {}
        self.completed_loads = {}
        self.completed_stores = {}
        self.new_request_original = OffloadingConnectorScheduler.on_new_request
        self.alloc_original = OffloadingConnectorScheduler.update_state_after_alloc
        self.metadata_original = OffloadingConnectorScheduler.build_connector_meta
        self.finish_original = OffloadingConnectorWorker.get_finished
        audit = self

        # Plain functions, not bound methods: vLLM calls these on instances,
        # so the instance must bind as the first argument.
        def on_new_request(connector, request):
            return audit.observe_request(connector, request)

        def update_state_after_alloc(connector, request, blocks, external_tokens):
            return audit.observe_load(connector, request, blocks, external_tokens)

        def build_connector_meta(connector, scheduler_output):
            return audit.observe_stores(connector, scheduler_output)

        def get_finished(worker, finished_req_ids):
            return audit.finished(worker, finished_req_ids)

        def external_audit_status(core):
            return audit.status(core)

        def external_audit_set_phase(core, phase):
            audit.phase = phase
            return phase

        def external_audit_request(core, request_id):
            return audit.rows.get(request_id)

        def external_audit_worker(worker):
            return audit.worker_status(worker)

        OffloadingConnectorScheduler.on_new_request = on_new_request
        OffloadingConnectorScheduler.update_state_after_alloc = update_state_after_alloc
        OffloadingConnectorScheduler.build_connector_meta = build_connector_meta
        OffloadingConnectorWorker.get_finished = get_finished
        # The hooks run in the forked EngineCore process; these utilities are
        # the only way the client process reads or sets that process's state.
        EngineCore.external_audit_status = external_audit_status
        EngineCore.external_audit_set_phase = external_audit_set_phase
        EngineCore.external_audit_request = external_audit_request
        WorkerBase.external_audit_worker = external_audit_worker

    def set_phase(self, llm, phase):
        self.phase = phase
        assert llm.llm_engine.engine_core.call_utility("external_audit_set_phase", phase) == phase

    def emit(self, kind, **fields):
        self.trace.write(json.dumps({"kind": kind, "phase": self.phase, **fields}) + "\n")

    def observe_request(self, connector, request):
        response = self.new_request_original(connector, request)
        assert len(request.prompt_token_ids) % BLOCK_SIZE == 0
        assert len(request.block_hashes) == len(request.prompt_token_ids) // BLOCK_SIZE
        signature = tuple(request.prompt_token_ids[:2])
        self.requests[request.request_id] = signature
        self.rows[request.request_id] = {
            "phase": self.phase,
            "signature": list(signature),
            "load_transfers": [],
        }
        if signature[0] == 0 or self.track_all:
            keys = [make_offload_key(h, 0) for h in request.block_hashes]
            assert len(set(keys)) == len(keys) == len(request.block_hashes)
            self.target_keys[signature] = keys
        self.emit("request", request_id=request.request_id, signature=list(signature))
        return response

    def observe_load(self, connector, request, blocks, external_tokens):
        response = self.alloc_original(connector, request, blocks, external_tokens)
        for job_id, job in connector._current_batch_load_jobs.items():
            if job.req_id != request.request_id or job_id in self.loads:
                continue
            assert external_tokens and external_tokens % BLOCK_SIZE == 0
            record = {
                "job_id": job_id,
                "request_id": job.req_id,
                "signature": list(self.requests[job.req_id]),
                "external_tokens": external_tokens,
                "external_blocks": len(job.src_spec.block_ids),
                "gpu_blocks": len(job.dst_spec.block_ids),
            }
            assert record["external_tokens"] // BLOCK_SIZE == record["external_blocks"]
            self.loads[job_id] = record
            self.emit("load_allocated", **record)
        return response

    def observe_stores(self, connector, scheduler_output):
        metadata = self.metadata_original(connector, scheduler_output)
        for job_id, job in metadata.store_jobs.items():
            assert job_id not in self.stores
            self.stores[job_id] = {
                "job_id": job_id,
                "request_id": job.req_id,
                "signature": list(self.requests[job.req_id]),
                "gpu_blocks": len(job.src_spec.block_ids),
                "external_blocks": len(job.dst_spec.block_ids),
            }
            self.emit("store_allocated", **self.stores[job_id])
        return metadata

    def finished(self, worker, finished_req_ids):
        """Insert an iterator-aware temporary spy, preserving native results."""
        assert worker.worker is not None
        original_results = worker.worker.get_finished
        captured = []

        def observed_results():
            for transfer in original_results():
                captured.append(transfer)
                yield transfer

        worker.worker.get_finished = observed_results
        try:
            response = self.finish_original(worker, finished_req_ids)
        finally:
            worker.worker.get_finished = original_results
        for transfer in captured:
            assert transfer.success
            if transfer.job_id in self.loads:
                allocated = self.loads[transfer.job_id]
                assert transfer.job_id not in self.completed_loads
                assert transfer.transfer_size == allocated["external_blocks"] * BLOCK_BYTES
                event = {
                    **allocated,
                    "bytes": transfer.transfer_size,
                    "transfer_ms": transfer.transfer_time * 1000,
                    "success": transfer.success,
                    "completion_phase": self.phase,
                }
                self.completed_loads[transfer.job_id] = event
                if allocated["request_id"] in self.rows:
                    self.rows[allocated["request_id"]]["load_transfers"].append(event)
                self.emit("load_completed", **event)
            elif transfer.job_id in self.stores:
                assert transfer.job_id not in self.completed_stores
                event = {
                    **self.stores[transfer.job_id],
                    "bytes": transfer.transfer_size,
                    "transfer_ms": transfer.transfer_time * 1000,
                    "success": transfer.success,
                    "completion_phase": self.phase,
                }
                self.completed_stores[transfer.job_id] = event
                self.emit("store_completed", **event)
            else:
                self.emit("other_transfer_completed", job_id=transfer.job_id)
        return response

    def status(self, core):
        connector = core.scheduler.get_kv_connector()
        scheduler = connector.connector_scheduler
        manager = scheduler.manager
        assert isinstance(manager, CPUOffloadingManager)
        statuses = {}
        for signature, keys in self.target_keys.items():
            ready = pending = missing = 0
            first_missing = None
            for index, key in enumerate(keys):
                chunk = manager._policy.get(key)
                if chunk is None:
                    missing += 1
                    first_missing = index if first_missing is None else first_missing
                elif chunk.is_ready:
                    ready += 1
                else:
                    pending += 1
            statuses[str(list(signature))] = {
                "keys": len(keys), "ready": ready, "pending": pending,
                "missing": missing, "first_missing": first_missing,
            }
        return {
            "target_signatures": len(statuses),
            "target_statuses": statuses,
            "pending_scheduler_jobs": len(scheduler._jobs),
            "pending_request_state": len(scheduler._req_status),
            "scheduler_has_requests": core.scheduler.has_requests(),
            "has_pending_push_work": connector.has_pending_push_work(),
            "manager_has_pending_work": manager.has_pending_work(),
            "prefix_cache_enabled": core.vllm_config.cache_config.enable_prefix_caching,
        }

    def worker_status(self, worker):
        """Peek only: do not pop any transfer or completion metadata."""
        connector = get_kv_transfer_group().connector_worker
        handler = connector.worker
        assert handler is not None
        num_banks = getattr(handler, "num_banks", 1)
        stripe = getattr(handler, "blocks_per_stripe", 1)
        assert num_banks == (self.num_banks if self.backend == "xmem" else 1)
        assert stripe == 1
        return {
            "worker_type": type(handler).__name__,
            "num_banks": num_banks,
            "blocks_per_stripe": stripe,
            "pending_loads": len(connector._load_jobs),
            "pending_store_submission": len(connector._unsubmitted_store_jobs),
            "unreported_completions": dict(connector._connector_worker_meta.completed_jobs),
            "pending_store_transfers": len(handler._store_handler._transfers),
            "pending_load_transfers": len(handler._load_handler._transfers),
            "pending_store_events": len(handler._store_handler._transfer_events),
            "pending_load_events": len(handler._load_handler._transfer_events),
        }

    def wait_ready(self, llm, require_pool, target_count, timeout=360, signatures=None):
        """A scheduler-only job can still be unfinished on the DMA worker."""
        deadline = time.monotonic() + timeout
        stable = 0
        while time.monotonic() < deadline:
            status = llm.llm_engine.engine_core.call_utility("external_audit_status")
            workers = llm.collective_rpc("external_audit_worker")
            pending = any(
                w["pending_loads"] or w["pending_store_submission"]
                or w["unreported_completions"] or w["pending_store_transfers"]
                or w["pending_load_transfers"] or w["pending_store_events"]
                or w["pending_load_events"]
                for w in workers
            )
            ready = not require_pool or (
                status["target_signatures"] == target_count
                and all(v["keys"] == v["ready"] == 800 for v in status["target_statuses"].values())
            )
            if signatures is not None:
                wanted = [status["target_statuses"].get(str(list(s))) for s in signatures]
                ready = all(v is not None and v["keys"] == v["ready"] > 0 for v in wanted)
            stable = stable + 1 if (
                not pending and not status["scheduler_has_requests"]
                and not status["pending_scheduler_jobs"]
                and not status["pending_request_state"]
                and not status["has_pending_push_work"]
                and not status["manager_has_pending_work"]
                and ready
            ) else 0
            self.emit("readiness", stable=stable, status=status, workers=workers)
            if stable == 2:
                return {"scheduler": status, "workers": workers}
            time.sleep(0.02)
        raise TimeoutError(f"External pool settlement timeout: {status}; workers={workers}")


class RequestObserver:
    """Observe native external request IDs and the native first-token stats."""

    def __init__(self, llm, audit, phase):
        self.llm = llm
        self.audit = audit
        self.phase = phase
        self.current = None
        self.prep = []
        self.original_add = llm.llm_engine.add_request
        self.original_update = llm.llm_engine.output_processor._update_stats_from_output
        assert llm.llm_engine.log_stats
        llm.llm_engine.add_request = self.add_request
        llm.llm_engine.output_processor._update_stats_from_output = self.update

    def add_request(self, external_id, *args, **kwargs):
        actual = self.original_add(external_id, *args, **kwargs)
        state = self.llm.llm_engine.output_processor.request_states[actual]
        expected = PROMPT_SIZE if self.current is None else self.current.get("prompt_tokens", PROMPT_SIZE)
        assert len(state.prompt_token_ids) == expected
        if self.current is not None:
            self.current["request_id"] = actual
            assert state.prompt_token_ids[:2] == self.current["signature"]
        return actual

    def update(self, state, output, *args, **kwargs):
        response = self.original_update(state, output, *args, **kwargs)
        if output.prefill_stats is None:
            return response
        stats = asdict(output.prefill_stats)
        assert sum((stats["num_local_cached_tokens"], stats["num_external_cached_tokens"])) == stats["num_cached_tokens"]
        assert stats["num_computed_tokens"] + stats["num_cached_tokens"] == stats["num_prompt_tokens"] == len(state.prompt_token_ids)
        record = {
            "request_id": state.request_id,
            "native_stats": stats,
            "ttft_ms": state.stats.first_token_latency * 1000,
            "scheduled_to_first_token_ms": (state.stats.first_token_ts - state.stats.scheduled_ts) * 1000,
        }
        if self.current is not None:
            assert state.request_id == self.current["request_id"]
            self.current.update(record)
        else:
            self.prep.append({"phase": self.phase, **record})
        return response

    def measured_call(self, prompt_value, sampling, row):
        assert self.current is None
        self.current = row
        started = time.perf_counter()
        try:
            output = self.llm.generate(prompt_value, sampling, use_tqdm=False)
        finally:
            self.current = None
        row["wall_ms"] = (time.perf_counter() - started) * 1000
        assert len(output) == 1 and len(output[0].outputs) == 1
        assert len(output[0].outputs[0].token_ids) == 1
        assert "ttft_ms" in row
        # Load records live in the EngineCore process, not in this one.
        proof = self.llm.llm_engine.engine_core.call_utility(
            "external_audit_request", row["request_id"]
        )
        assert proof is not None, row["request_id"]
        assert list(proof["signature"]) == row["signature"]
        assert proof["phase"] == row["phase"]
        row["load_transfers"] = proof["load_transfers"]
        completion = output[0].outputs[0]
        row["token"] = completion.token_ids[0]
        try:
            row["logprob"] = completion.logprobs[0][row["token"]].logprob
        except (TypeError, KeyError, IndexError, AttributeError):
            row["logprob"] = None
        return row


def summarize(rows):
    assert rows
    times = [r["ttft_ms"] for r in rows]
    stats = [r["native_stats"] for r in rows]
    return {
        "count": len(rows),
        "mean_ttft_ms": statistics.fmean(times),
        "median_ttft_ms": statistics.median(times),
        "max_ttft_ms": max(times),
        "mean_wall_ms": statistics.fmean(r["wall_ms"] for r in rows),
        "local_tokens_total": sum(s["num_local_cached_tokens"] for s in stats),
        "external_tokens_total": sum(s["num_external_cached_tokens"] for s in stats),
        "computed_tokens_total": sum(s["num_computed_tokens"] for s in stats),
        "load_jobs_total": sum(len(r["load_transfers"]) for r in rows),
        "load_bytes_total": sum(e["bytes"] for r in rows for e in r["load_transfers"]),
        "actual_external_token_fraction": sum(s["num_external_cached_tokens"] for s in stats) / (len(rows) * PROMPT_SIZE),
    }


def check_rows(rows):
    failures = []
    for row in rows:
        native = row["native_stats"]
        if row["nominal_hit"]:
            expected = (0, PROMPT_SIZE, 0, 1, FULL_BYTES)
        else:
            expected = (0, 0, PROMPT_SIZE, 0, 0)
        actual = (
            native["num_local_cached_tokens"],
            native["num_external_cached_tokens"],
            native["num_computed_tokens"],
            len(row["load_transfers"]),
            sum(t["bytes"] for t in row["load_transfers"]),
        )
        if actual != expected:
            failures.append({"phase": row["phase"], "iteration": row["original_ttft_iteration"], "expected": expected, "actual": actual})
    return failures


def run_length_sweep(args, llm, audit, observer, result, rows):
    """Original TTFT loop per length: 13 cold prompts, then the same 13 again.

    With GPU-local prefix caching off, the first pass is a full prefill and the
    second is a full external load. Greedy sampling makes the first token
    comparable between the two passes of the same prompt.
    """
    lengths = [int(v) for v in args.length_sweep.split(",")]
    sampling = SamplingParams(max_tokens=1, detokenize=False, ignore_eos=True, temperature=0.0, logprobs=1)
    result.update({"mode": "length_sweep", "lengths_k": lengths, "prompt_tokens": None, "hit_percent": None})
    for i, k in enumerate(lengths):
        n = k << 10
        signatures = [(i, j) for j in range(ITERATIONS)]
        for kind in ("cold", "hit"):
            observer.phase = f"{kind}_{k}k"
            audit.set_phase(llm, observer.phase)
            for j, signature in enumerate(signatures):
                value = TokensPrompt(prompt_token_ids=[signature[0]] + [signature[1]] * (n - 1))
                rows.append(observer.measured_call(value, sampling, {
                    "length_k": k, "prompt_tokens": n, "kind": kind, "iteration": j,
                    "signature": list(signature), "phase": observer.phase,
                }))
                print("MEASURED", json.dumps(rows[-1]), flush=True)
            # Stores of the cold pass must be complete before the hit pass.
            audit.wait_ready(llm, require_pool=False, target_count=0,
                             signatures=signatures if kind == "cold" else None)
        print("LENGTH_DONE", k, flush=True)
    result["rows"] = rows
    failures, summary = [], {}
    for k in lengths:
        n = k << 10
        cold = [r for r in rows if r["length_k"] == k and r["kind"] == "cold"]
        hit = [r for r in rows if r["length_k"] == k and r["kind"] == "hit"]
        for r in cold + hit:
            s = r["native_stats"]
            actual = (s["num_local_cached_tokens"], s["num_external_cached_tokens"], s["num_computed_tokens"],
                      len(r["load_transfers"]), sum(t["bytes"] for t in r["load_transfers"]))
            expected = (0, 0, n, 0, 0) if r["kind"] == "cold" else (0, n, 0, 1, n * KV_BYTES_PER_TOKEN)
            if actual != expected:
                failures.append({"length_k": k, "kind": r["kind"], "iteration": r["iteration"], "expected": expected, "actual": actual})
        pairs = list(zip(cold, hit))
        diffs = [abs(c["logprob"] - h["logprob"]) for c, h in pairs if c["logprob"] is not None and h["logprob"] is not None]
        transfers = [t["transfer_ms"] for r in hit for t in r["load_transfers"]]
        summary[str(k)] = {
            "cold_median_ttft_ms": statistics.median(r["ttft_ms"] for r in cold),
            "hit_median_ttft_ms": statistics.median(r["ttft_ms"] for r in hit),
            "hit_mean_ttft_ms": statistics.fmean(r["ttft_ms"] for r in hit),
            "hit_first_ttft_ms": hit[0]["ttft_ms"],
            "hit_median_transfer_ms": statistics.median(transfers) if transfers else None,
            "same_first_token": sum(c["token"] == h["token"] for c, h in pairs),
            "pairs": len(pairs),
            "max_logprob_diff": max(diffs) if diffs else None,
        }
    result["summary"] = summary
    result["gate_failures"] = failures
    result["gate_pass"] = not failures
    result["status"] = "verified_external" if not failures else "gate_failed"


def sweep_selection(percent, count):
    """tput's hit selector, first `count` positions of its 100-position cycle."""
    hit_indexes = {int(i * 100 / percent) for i in range(percent)}
    assert len(hit_indexes) == percent
    flags = [i in hit_indexes for i in range(count)]
    assert flags.count(False) * 100 == count * (100 - percent), (percent, flags.count(False))
    return flags


HIT_SWEEP_POOL = 4
HIT_SWEEP_COUNT = 50


def run_hit_sweep(args, llm, audit, observer, result, rows):
    """Mean TTFT by hit rate at 100K, one request at a time.

    A pool of 4 hit prompts is stored first. For each hit rate, 50 requests
    follow tput's hit/miss order: hits cycle over the pool, every miss is a
    prompt never seen before. Each request is checked individually: a hit must
    be a full external load, a miss a full compute.
    """
    rates = [int(v) for v in args.hit_sweep.split(",")]
    sampling = SamplingParams(max_tokens=1, detokenize=False, ignore_eos=True)
    result.update({"mode": "hit_sweep", "hit_rates": rates, "hit_percent": None,
                   "hit_pool_prompts": HIT_SWEEP_POOL, "requests_per_rate": HIT_SWEEP_COUNT})
    pool = [(0, i + 3) for i in range(HIT_SWEEP_POOL)]
    observer.phase = "prime"
    audit.set_phase(llm, "prime")
    for j, signature in enumerate(pool):
        rows.append(observer.measured_call(prompt(signature), sampling, {
            "rate": None, "nominal_hit": False, "iteration": j,
            "signature": list(signature), "phase": "prime"}))
        print("MEASURED", json.dumps(rows[-1]), flush=True)
    audit.wait_ready(llm, require_pool=False, target_count=0, signatures=pool)
    hit_idx = miss_idx = 0
    for rate in rates:
        observer.phase = f"rate_{rate}"
        audit.set_phase(llm, observer.phase)
        for j, is_hit in enumerate(sweep_selection(rate, HIT_SWEEP_COUNT)):
            if is_hit:
                signature = pool[hit_idx % HIT_SWEEP_POOL]
                hit_idx += 1
            else:
                signature = (1, 1000 + miss_idx)
                miss_idx += 1
            rows.append(observer.measured_call(prompt(signature), sampling, {
                "rate": rate, "nominal_hit": is_hit, "iteration": j,
                "signature": list(signature), "phase": observer.phase}))
            print("MEASURED", json.dumps(rows[-1]), flush=True)
            if not is_hit:
                # The miss is being stored: let it finish before the next request.
                audit.wait_ready(llm, require_pool=False, target_count=0, signatures=[signature])
        print("RATE_DONE", rate, flush=True)
    result["rows"] = rows
    failures, summary = [], {}
    for r in rows:
        s = r["native_stats"]
        actual = (s["num_local_cached_tokens"], s["num_external_cached_tokens"], s["num_computed_tokens"],
                  len(r["load_transfers"]), sum(t["bytes"] for t in r["load_transfers"]))
        expected = (0, PROMPT_SIZE, 0, 1, FULL_BYTES) if r["nominal_hit"] else (0, 0, PROMPT_SIZE, 0, 0)
        if actual != expected:
            failures.append({"phase": r["phase"], "iteration": r["iteration"], "expected": expected, "actual": actual})
    for rate in rates:
        part = [r for r in rows if r["rate"] == rate]
        hits = [r["ttft_ms"] for r in part if r["nominal_hit"]]
        misses = [r["ttft_ms"] for r in part if not r["nominal_hit"]]
        summary[str(rate)] = {
            "requests": len(part), "hits": len(hits), "misses": len(misses),
            "mean_ttft_ms": statistics.fmean(r["ttft_ms"] for r in part),
            "median_ttft_ms": statistics.median(r["ttft_ms"] for r in part),
            "hit_mean_ttft_ms": statistics.fmean(hits) if hits else None,
            "hit_median_ttft_ms": statistics.median(hits) if hits else None,
            "miss_mean_ttft_ms": statistics.fmean(misses) if misses else None,
        }
    result["summary"] = summary
    result["gate_failures"] = failures
    result["gate_pass"] = not failures
    result["status"] = "verified_external" if not failures else "gate_failed"


def run(args):
    reset, hit_prompts, selected, selection_rows = workload(args.hit_percent)
    if args.dry_run and args.hit_sweep:
        print(json.dumps({r: sweep_selection(int(r), HIT_SWEEP_COUNT).count(False) for r in args.hit_sweep.split(",")}))
        return
    if args.dry_run:
        assert ITERATIONS == 13
        if args.hit_percent == 100:
            assert len(hit_prompts) == 13
        print(json.dumps({"hit_percent": args.hit_percent, "iterations_per_pass": ITERATIONS, "selection": selection_rows}, indent=2))
        return
    output = Path(args.output).resolve()
    assert not output.exists()
    assert output.parent.is_dir()
    assert hashlib.sha256(Path(__file__).parents[2].joinpath("kvcache_benchmark.py").read_bytes()).hexdigest() == ORIGINAL_SHA256
    audit = NativeAudit(output.with_suffix(".transfers.jsonl"), args.backend, track_all=bool(args.length_sweep or args.hit_sweep))
    audit.num_banks = args.num_banks
    result = {
        "status": "initialized", "backend": args.backend, "cache_gib": CACHE_GIB,
        "prompt_tokens": PROMPT_SIZE, "hit_percent": args.hit_percent,
        "iterations_per_pass": ITERATIONS, "singleton": True,
        "enable_prefix_caching": False, "local_gpu_prefix_clear": False,
        "num_banks": args.num_banks, "bank_id": 1, "blocks_per_stripe": 1,
        "roc_p2p_sdma_size": os.environ.get("ROC_P2P_SDMA_SIZE", "default"),
        "selection_window": "input_index=0..12 of original tput selection reset per pass",
        "nominal_hit_is_external_ratio": False,
        "gpu_max_hw_queues": os.environ.get("GPU_MAX_HW_QUEUES", "default"),
        "xmem_load_issued_by": "bank GPUs" if args.source_dma else "compute GPU",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    rows = []
    try:
        connector_config = KVTransferConfig(
            kv_connector="OffloadingConnector", kv_role="kv_both",
            kv_connector_extra_config={
                "block_size": BLOCK_SIZE, "cpu_bytes_to_use": CACHE_GIB << 30,
                "num_cpu_blocks": CACHE_TOKENS // BLOCK_SIZE,
                "bank_id": 1, "num_banks": args.num_banks, "blocks_per_stripe": 1,
                **({"source_dma_device_offset": 1} if args.source_dma else {}),
            },
        )
        llm = LLM(
            model=MODEL, block_size=BLOCK_SIZE, enable_prefix_caching=False,
            kv_transfer_config=connector_config, kv_offload_mtier=args.backend == "xmem",
            max_model_len=128 << 10, gpu_memory_utilization=0.95,
            disable_log_stats=False,
        )
        observer = RequestObserver(llm, audit, "prepare_reset")
        sampling = SamplingParams(max_tokens=1, detokenize=False, ignore_eos=True)
        if args.length_sweep:
            run_length_sweep(args, llm, audit, observer, result, rows)
            return
        if args.hit_sweep:
            run_hit_sweep(args, llm, audit, observer, result, rows)
            return
        print("PREPARATION_RESET", flush=True)
        audit.set_phase(llm, "prepare_reset")
        llm.generate(reset, sampling, use_tqdm=False)
        result["reset_ready"] = audit.wait_ready(llm, require_pool=False, target_count=0)
        print("PREPARATION_HIT_POOL", flush=True)
        observer.phase = "prepare_hits"
        audit.set_phase(llm, "prepare_hits")
        llm.generate(hit_prompts, sampling, use_tqdm=False)
        result["pool_ready"] = audit.wait_ready(llm, require_pool=True, target_count=len(hit_prompts))
        result["preparation_native_stats"] = observer.prep
        print("POOL_READY", flush=True)
        result["status"] = "measured"
        for pass_index in range(2):
            observer.phase = f"external_{pass_index + 1}"
            audit.set_phase(llm, observer.phase)
            for prompt_value, selection in zip(selected, selection_rows):
                rows.append(observer.measured_call(prompt_value, sampling, {
                    **selection, "pass_index": pass_index, "phase": audit.phase,
                }))
                print("MEASURED", json.dumps(rows[-1]), flush=True)
            audit.wait_ready(llm, require_pool=False, target_count=len(hit_prompts))
        # Cold prompts, after both hit passes so their stores cannot evict hits.
        if args.miss_count:
            observer.phase = "miss"
            audit.set_phase(llm, "miss")
            for i in range(args.miss_count):
                signature = (1, 1000 + i)
                rows.append(observer.measured_call(prompt(signature), sampling, {
                    "input_index": i, "nominal_hit": False, "pool_index": None,
                    "original_ttft_iteration": i, "signature": list(signature),
                    "pass_index": 2, "phase": "miss",
                }))
                print("MEASURED", json.dumps(rows[-1]), flush=True)
            audit.wait_ready(llm, require_pool=False, target_count=0)
        result["rows"] = rows
        result["summary"] = {f"external_{p+1}": summarize([r for r in rows if r["pass_index"] == p]) for p in range(2)}
        if args.miss_count:
            result["summary"]["miss"] = summarize([r for r in rows if r["phase"] == "miss"])
        result["gate_failures"] = check_rows(rows)
        result["gate_pass"] = not result["gate_failures"]
        result["status"] = "verified_external" if result["gate_pass"] else "gate_failed"
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = repr(exc)
        result["rows"] = rows
        raise
    finally:
        with output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        print("RESULT", json.dumps({"status": result["status"], "summary": result.get("summary"), "gate_failures": result.get("gate_failures"), "error": result.get("error")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "xmem"), required=True)
    parser.add_argument("--hit-percent", type=int, default=100, choices=range(101))
    parser.add_argument("--output", required=True)
    parser.add_argument("--miss-count", type=int, default=0)
    parser.add_argument("--source-dma", action="store_true")
    parser.add_argument("--length-sweep", default="", help="comma-separated prompt lengths in K")
    parser.add_argument("--hit-sweep", default="", help="comma-separated hit rates in percent")
    parser.add_argument("--num-banks", type=int, default=7)
    parser.add_argument("--dry-run", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
