"""Run the UNMODIFIED kvcache_benchmark.py, optionally one backend only.

The benchmark file on disk is never changed. With MODE=cpu or MODE=xmem the
single line ``for use_xmem in (False, True):`` is replaced in memory so that
only that pass runs. With TRACE=path, read-only hooks in the engine process
record per request what the offload connector did; benchmark logic is untouched.
"""
import os
import sys
import time

import vllm_platform_override  # noqa: F401  (must precede vLLM)

path = os.environ["BENCH"]
source = open(path).read()
mode = os.environ.get("MODE", "xmem")
loop = "for use_xmem in (False, True):"
assert source.count(loop) == 1 and mode in ("cpu", "xmem", "both")
if mode != "both":
    source = source.replace(loop, "for use_xmem in (%s,):" % (mode == "xmem"))
    print("PASS_SELECTED: %s only; loop line replaced in memory only" % mode, flush=True)

# Optional VARIANT (not the original benchmark): keep only capacity/N hit prompts
# so that stored misses have room and do not evict hits.
divisor = int(os.environ.get("HIT_POOL_DIVISOR", "1"))
if divisor != 1:
    for old, new in (
        ("hit_prompts_count = cache_prompts_capacity\n", "hit_prompts_count = cache_prompts_capacity // %d\n" % divisor),
        ("max(cache_prompts_capacity, NUM_PROMPTS // 100)", "max(cache_prompts_capacity // %d, NUM_PROMPTS // 100)" % divisor),
    ):
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    print("VARIANT: hit pool = capacity // %d (in memory only)" % divisor, flush=True)

if os.environ.get("TRACE"):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler as Sched,
    )
    from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager as Manager

    log = open(os.environ["TRACE"], "x", buffering=1)
    new0 = Sched.on_new_request
    alloc0 = Sched.update_state_after_alloc
    store0 = Manager.prepare_store

    def on_new(self, request):
        install_timing()
        out = new0(self, request)
        ids = request.prompt_token_ids
        log.write("N %s %d %d %d %.4f\n" % (request.request_id, ids[0], ids[1], len(ids), time.monotonic()))
        return out

    def alloc(self, request, blocks, external):
        log.write("L %s %d %.4f\n" % (request.request_id, external, time.monotonic()))
        return alloc0(self, request, blocks, external)

    def store(self, keys, ctx):
        keys = list(keys)
        out = store0(self, keys, ctx)
        log.write("S %s %d %d %d %.4f\n" % (
            ctx.req_id, len(keys),
            -1 if out is None else len(out.keys_to_store),
            -1 if out is None else len(out.evicted_keys), time.monotonic()))
        return out

    timing_installed = []

    def install_timing():
        # Called lazily inside the engine process: importing the worker
        # modules before the engine forks breaks GPU initialisation.
        if timing_installed or not os.environ.get("TRACE_TIMING"):
            return
        timing_installed.append(1)
        # Timing only: how long each transfer submission blocks the engine
        # thread (T), the GPU-measured transfer time (F), and each model step (E).
        from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler as CpuH
        from vllm.v1.kv_offload.xmem.worker import StripedOffloadingHandlerMTier as XmemH
        from vllm.v1.worker.gpu_worker import Worker

        def wrap_handler(cls):
            submit0 = cls.transfer_async
            done0 = cls.get_finished

            def submit(self, job_id, src_spec, dst_spec):
                t = time.perf_counter()
                out = submit0(self, job_id, src_spec, dst_spec)
                log.write("T %s %d %.3f %.4f\n" % (
                    "store" if self.gpu_to_cpu else "load", job_id,
                    (time.perf_counter() - t) * 1e3, time.monotonic()))
                return out

            def done(self):
                out = done0(self)
                for r in out:
                    log.write("F %s %d %d %.3f %.4f\n" % (
                        "store" if self.gpu_to_cpu else "load", r.job_id,
                        r.transfer_size, r.transfer_time * 1e3, time.monotonic()))
                return out

            cls.transfer_async = submit
            cls.get_finished = done

        wrap_handler(CpuH)
        if XmemH.transfer_async is not CpuH.transfer_async:
            wrap_handler(XmemH)
        exec0 = Worker.execute_model

        def execute(self, *a, **k):
            t = time.perf_counter()
            out = exec0(self, *a, **k)
            log.write("E %.3f %.4f\n" % ((time.perf_counter() - t) * 1e3, time.monotonic()))
            return out

        Worker.execute_model = execute

    # Plain functions: vLLM calls these on instances.
    Sched.on_new_request = on_new
    Sched.update_state_after_alloc = alloc
    Manager.prepare_store = store

sys.argv = ["kvcache_benchmark.py"] + sys.argv[1:]
exec(compile(source, path, "exec"), {"__name__": "__main__", "__file__": path})
