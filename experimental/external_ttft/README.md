# Sequential external-offload TTFT

These are experiment-only benchmark wrappers. Neither the original
`kvcache_benchmark.py` nor the vLLM source is modified.

## Configuration (fixed for this run)

- Qwen3-30B-A3B-Instruct-2507; prompt = 102400 tokens; 1 generated token
- 128 GiB external client pool; `CACHE_TOKENS // PROMPT_SIZE = 13`
- Two passes of **13 synchronous singleton `llm.generate` calls** (not a batch).
- Reset + hit pool preparation and external-write settling are untimed.
- **`enable_prefix_caching=False`; no `reset_prefix_cache` call.**
- Each backend gets a new engine and new M-Tier server; GPU 0 holds one engine.
- X-Mem: **7 physical banks** (`bank_id=1`, `blocks_per_stripe=1`), block size 128.
- `experimental/env/run.sh` (see `experimental/env/SETUP.md`), ROCm 10.2 only.

## Worker

`worker.py --backend cpu|xmem --hit-percent P --output FILE.json`

Original hit/miss selectors and prompt construction are limited to input indexes
0..12 of the original tput selection. Unlike the original TTFT, each pass
reproduces tput's prefix-cache warming for hit prompts. This is chosen so that
selected hit requests actually load from the external cache.
Native stats distinguish local cached tokens, external tokens, and computed
tokens. The worker also records request IDs, real load job IDs and exact
completed physical `TransferResult.transfer_size` values.

A nominal hit is verified external only when native locality is
`local=0, external=102400, computed=0`, and one corresponding physical load
completed with **10,066,329,600 bytes**. A miss has no load and no cache token.
A full external load's request-specific proof is more important than aggregate
transfer-size metrics.

Each condition has an independent output directory and a `transfers.jsonl`
trace. Output files and failed artifacts are never overwritten.
`verify_gate.py --output-dir NEW_EMPTY_DIR` runs 100% CPU then 7-bank X-Mem;
stops on an error/failed gate, cleans its own children on exit.

## Important selection window limitation

When N=13, the literal original selector yields nominal hit counts:

| nominal rate | nominal hits in each 13-call pass |
|---|---:|
| 60% | 8 (61.54%) |
| 75% | 10 (76.92%) |
| 90% | 12 (92.31%) |
| 92% | 12 (92.31%) |
| 94% | 13 (100%) |
| 96% | 13 (100%) |
| 98% | 13 (100%) |
| 100% | 13 (100%) |

This **does not reliably sweep external hit ratio** at high percentages.
Do not claim high-rate sweep sensitivity from a duplicate 13/13 selection.
A separate explicitly spaced-threshold workload is required to expose distinct
rate comparisons at 94/96/98% while preserving the original 13-call TTFT count.
It must not be silently substituted as the original set's exact rate selection.

## Static checks

- `python -m py_compile worker.py verify_gate.py`
- `bash ../env/run.sh test_observers.py` (no GPU)
- worker CLI `--dry-run` for selector and iteration tokens

`test_observers.py` is a non-engine mock contract test of native class-level
hook invocation, request/slot matching, exactly one load's native bytes,
readiness serialization, and event identity. It is **not a physical-load gate**.
