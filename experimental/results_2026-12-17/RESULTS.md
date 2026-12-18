# CPU offloading vs X-Mem offloading in vLLM — results of 2026-12-17

Model Qwen3-30B-A3B-Instruct-2507, vLLM v0.31.0 + X-Mem, ROCm 10.2, 8× MI355X.
GPU 0 runs vLLM; GPUs 1–7 are the seven X-Mem banks (192 GiB each).
Benchmark: unmodified `kvcache_benchmark.py` (sha256 19780bfb…), `--no-prefix-caching`,
60 GiB offload pool, block size 128. Each run uses a fresh M-Tier server and engine.

"7-GPU X-Mem" = seven banks, each bank's GPU writes its share into GPU 0
(`VLLM_XMEM_SOURCE_DMA_DEVICE_OFFSET=1`). "Striped" = seven banks, GPU 0 reads all of them.

## 1. TTFT by prompt length (`--ttft`, mean of 6 calls)

Load = second pass, the KV is read back from CPU memory / X-Mem.

| length | CPU | X-Mem 1-bank | Striped X-Mem | 7-GPU X-Mem |
|---:|---:|---:|---:|---:|
| 1K | 11 ms | 12 | 11 | 11 |
| 10K | 33 | 30 | 24 | 18 |
| 20K | 52 | 47 | 36 | 23 |
| 30K | 77 | 69 | 51 | 30 |
| 40K | 95 | 85 | 60 | 35 |
| 50K | 115 | 101 | 76 | 41 |
| 60K | 138 | 122 | 81 | 48 |
| 70K | 156 | 139 | 94 | 53 |
| 80K | 181 | 161 | 112 | 61 |
| 90K | 201 | 178 | 115 | 67 |
| 100K | 219 | 195 | 136 | 71 |
| 100K vs CPU | – | −11% | −38% | −68% |

- 1K row: measured with the load warm-up (`VLLM_KV_OFFLOAD_WARMUP_LOAD=1`). Without it CPU
  and 7-GPU read 37 and 40 ms because the first load of an engine creates driver queues.
  Rows 10K–100K were measured without warm-up; the warm-up cost does not fall in them.
- Prefill (first pass, full compute) is the same for all four: 27.2–27.3 s at 100K.
- CPU and 7-GPU were each measured twice with fresh engines; all 11 lengths agree within 2 ms.
- Separately verified at 100K with per-request checks (128 GiB pool, 26 requests each):
  every load was local 0 / external 102,400 tokens / 10.07 GB; load bandwidth
  CPU 57 GB/s, striped 149 GB/s, 7-GPU 346 GB/s.

## 2. Throughput (`--tput`, 1000 prompts of 10K submitted at once)

### 2a. Benchmark exactly as written

| nominal hit | CPU tok/s | X-Mem tok/s | X-Mem/CPU | actual full hits CPU | actual full hits X-Mem |
|---:|---:|---:|---:|---:|---:|
| 100% | 555,285 | 2,756,937 | 4.96 | 1000 | 1000 |
| 98% | 427,242 | 1,315,519 | 3.08 | 980 | 980 |
| 96% | 306,079 | 165,490 | 0.54 | 944 | 809 |
| 94% | 122,226 | 134,673 | 1.10 | 763 | 760 |
| 92% | 107,270 | 116,104 | 1.08 | 723 | 729 |
| 90% | 94,703 | 102,133 | 1.08 | 684 | 690 |

Only the 100% and 98% rows compare like with like. From 96% down, the nominal hit rate is
not the real one: the pool holds exactly the 64 hit prompts, so every stored miss evicts a
hit prompt, which then misses, is recomputed and stored, evicting another. At 96% the CPU
run kept 944 real hits while the X-Mem run kept 809, because blocks that are being read
cannot be evicted: slow CPU loads keep blocks pinned (112 store attempts failed, hits
survived), fast X-Mem loads release them (all stores succeeded, hits were evicted).

### 2b. Variant: hit pool = half the capacity (32 prompts), so misses have room

One-line change applied in memory at launch (`HIT_POOL_DIVISOR=2`); the file is untouched.
In all 12 runs the real number of full hits equals the nominal one and no store failed.

| hit rate | CPU tok/s | X-Mem tok/s | X-Mem/CPU | CPU time | X-Mem time |
|---:|---:|---:|---:|---:|---:|
| 100% | 553,317 | 2,702,535 | 4.88 | 18.5 s | 3.8 s |
| 98% | 420,964 | 1,219,840 | 2.90 | 24.3 | 8.4 |
| 96% | 347,477 | 710,369 | 2.04 | 29.5 | 14.4 |
| 94% | 298,319 | 484,772 | 1.63 | 34.3 | 21.1 |
| 92% | 269,525 | 367,939 | 1.37 | 38.0 | 27.8 |
| 90% | 231,850 | 295,983 | 1.28 | 44.2 | 34.6 |

Each extra 2% of misses (20 prompts) adds roughly 5–7 s on both backends: that is the
compute cost of the misses (about 5 s per 100 misses higher on X-Mem than on CPU, see 2c). X-Mem saves about 10–15 s of
transfer time at every hit rate; the ratio shrinks as compute takes a larger share.

### 2c. 1-bank and striped X-Mem (added later the same day; logs in `logs/tput_1bank_striped/`)

"X-Mem" in 2a/2b is the 7-GPU mode. 1-bank = `--mtier-banks 1`; striped = `--mtier-banks 7`
without `VLLM_XMEM_SOURCE_DMA_DEVICE_OFFSET` (GPU 0 reads). Single runs, warm-up on.

Half-pool variant (real full hits = nominal and no failed store in all 24 runs), tok/s:

| hit rate | CPU | 1-bank | striped | 7-GPU |
|---:|---:|---:|---:|---:|
| 100% | 553,317 | 637,310 | 816,404 | 2,702,535 |
| 98% | 420,964 | 457,114 | 526,558 | 1,219,840 |
| 96% | 347,477 | 358,138 | 396,990 | 710,369 |
| 94% | 298,319 | 290,916 | 319,855 | 484,772 |
| 92% | 269,525 | 246,690 | 268,031 | 367,939 |
| 90% | 231,850 | 213,525 | 227,731 | 295,983 |

Time from first to last request being scheduled (s), 100% -> 90%:
CPU 17.1 -> 42.2 (+25.1), 1-bank 14.8 -> 45.8 (+31.1), striped 11.4 -> 43.0 (+31.6),
7-GPU 3.5 -> 33.1 (+29.6). The 100 misses cost about 5-6 s more on every X-Mem mode than
on CPU, which is why 1-bank and striped fall to or below CPU from 94-92% down.
Cause, checked afterwards (logs in `logs/tput_miss_cost/`, tool `tools/contention_probe.py`):
- The "+5-6 s" overstates it. At 90% there are 100 fewer hits to load than at 100%, which
  removes 1.7 s from CPU but only 0.3 s from 7-GPU, and CPU varied by 2.4 s between two
  runs of the same 90% condition (44.2 s and 46.6 s; the X-Mem modes repeated within 1 s).
- Time that is not load time at 90% (total minus 0.9 x the 100% time): CPU 27.5-29.9 s,
  7-GPU 31.2 s, striped 32.7-33.7 s, 1-bank 33.5 s.
- Submitting transfers does not block the engine (under 1.5 s in total in every mode).
- Standalone test, 30 GB copied into GPU 0 while GPU 0 runs matmuls, 256 KiB fragments:
  copy issued by GPU 0 from another GPU (1-bank / striped path): together = sum, no overlap;
  copy from CPU memory: 9% shorter than the sum; copy issued by the other GPU (7-GPU path):
  35% shorter than the sum (most of the copy hidden under compute).
  So GPU-0-issued copies (1-bank and striped loads, and all X-Mem stores) take GPU 0 away
  from the model, CPU copies overlap a little, bank-GPU-issued copies overlap almost fully.
- Not done: measuring the overlap inside vLLM itself; the standalone test ran once (median of 5).

Benchmark as written, tok/s (real full hits out of 1000 requests in brackets):

| nominal hit | CPU | 1-bank | striped | 7-GPU |
|---:|---:|---:|---:|---:|
| 100% | 555,285 (1000) | 637,082 (1000) | 889,551 (1000) | 2,756,937 (1000) |
| 98% | 427,242 (980) | 463,484 (980) | 502,290 (977) | 1,315,519 (980) |
| 96% | 306,079 (944) | 314,801 (944) | 348,773 (944) | 165,490 (809) |
| 94% | 122,226 (763) | 115,979 (763) | 120,444 (765) | 134,673 (760) |
| 92% | 107,270 (723) | 102,057 (729) | 106,057 (723) | 116,104 (729) |
| 90% | 94,703 (684) | 89,941 (689) | 93,908 (691) | 102,133 (690) |

Striped at 100% read 816K in one run and 890K in the other: run-to-run spread about 9%.

### 2d. 60/70/80% hit (logs in `logs/tput_60_70_80/`; single runs, warm-up on)

Half-pool variant, tok/s (real full hits = nominal, no failed store in all 12 runs):

| hit rate | CPU | 1-bank | striped | 7-GPU |
|---:|---:|---:|---:|---:|
| 80% | 135,697 | 127,382 | 133,011 | 149,713 |
| 70% | 95,930 | 90,663 | 93,638 | 100,380 |
| 60% | 74,329 | 70,193 | 71,820 | 75,293 |

Benchmark as written, tok/s (real full hits out of 1000 requests in brackets):

| nominal hit | CPU | 1-bank | striped | 7-GPU |
|---:|---:|---:|---:|---:|
| 80% | 62,258 (495) | 58,992 (497) | 60,752 (504) | 62,519 (496) |
| 70% | 33,607 (58) | 31,805 (58) | 32,375 (58) | 32,424 (59) |
| 60% | 31,770 (3) | 30,061 (4) | 30,461 (4) | 30,526 (4) |

As written, nominal 70% is about 6% real hits and nominal 60% is under 1%: these rows
measure almost pure recompute, not offloading.

### 2e. X-Mem with GPU-to-GPU copies sent to the driver copy path (`ROC_P2P_SDMA_SIZE=128`)

HIP sends a GPU-to-GPU copy to a GPU kernel when a fragment is below a size threshold
(between 1 and 2 MB as measured) and to the driver copy path (SDMA, presumably) above it.
vLLM's fragments are 256 KiB. The environment variable `ROC_P2P_SDMA_SIZE` (KB) lowers the
threshold; no vLLM change. Not in the official HIP documentation; found in the library and
referenced in ROCm/rocm-systems PR #12953. Logs in `logs/tput_sdma/`.

Standalone overlap test (`tools/contention_probe.py`): with the setting, both GPU-0-issued
and bank-GPU-issued copies overlap fully with compute on GPU 0 (together = the longer of the two).

Real X-Mem worker, 100K load, 7 banks: GPU 0 reads 193 -> 65 GB/s; bank GPUs write
353 -> 253 GB/s (submit call 4.7 -> 18.9 ms); store 62 -> 158 ms. Data equal in all cases.

Throughput, half-pool variant, tok/s (real hits = nominal, no failed stores; single runs):

| hit rate | CPU | 1-bank kernel | 1-bank driver | striped kernel | striped driver | 7-GPU kernel | 7-GPU driver |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | 553,317 | 637,310 | 642,554 | 816,404 | 629,041 | 2,702,535 | 2,130,401 |
| 90% | 231,850 | 213,525 | 300,599 | 227,731 | 300,704 | 295,983 | 284,127 |

At 90% one bank through the driver path (300.6K) matches seven banks through kernels (296.0K):
with misses in the mix, whether the copy overlaps with compute matters as much as bandwidth.

### 2f. Full rerun with the driver copy path (`ROC_P2P_SDMA_SIZE=128`, "DMA version"), warm-up on

X-Mem columns use `ROC_P2P_SDMA_SIZE=128`; CPU is unaffected by the flag. Logs: `logs/ttft_sdma/`, `logs/tput_sdma/`, `logs/ttft_hit_sweep/`.

**Table A. Load time by prompt length (original `--ttft --no-prefix-caching`, mean of 6, ms)**

| Length | CPU | 1-bank DMA | Striped DMA | 7-GPU DMA |
|---|---|---|---|---|
| 1K | 11 | 12 | 12 | 11 |
| 10K | 33 | 32 | 30 | 19 |
| 20K | 51 | 49 | 48 | 25 |
| 30K | 76 | 71 | 69 | 35 |
| 40K | 95 | 87 | 87 | 42 |
| 50K | 115 | 105 | 104 | 47 |
| 60K | 138 | 126 | 125 | 57 |
| 70K | 156 | 142 | 143 | 63 |
| 80K | 180 | 164 | 165 | 75 |
| 90K | 200 | 181 | 181 | 80 |
| 100K | 219 | 199 | 198 | 85 |

Prefill (miss) at 100K: 27.2-27.4 s in all four. Striping gives nothing on the driver path when GPU 0 issues the copies (one-link level); kernel version was 195 / 136 / 71 ms at 100K.

**Table B. Throughput by hit rate (half-pool variant, tok/s, ratio to CPU)**

Real hits = nominal and no failed stores in all 39 runs. Cells marked * are the median of 3 runs (values in brackets); others are single runs. CPU values are from 2b/2d.

| Hit | CPU | 1-bank DMA | Striped DMA | 7-GPU DMA |
|---|---|---|---|---|
| 100% | 553,317 | 642,554 (1.16) | 629,041 (1.14) | 2,130,401 (3.85) |
| 98% | 420,964 | 481,458* (1.14) [474,959 / 481,458 / 560,670] | 555,358* (1.32) [454,526 / 555,358 / 564,411] | 1,047,409 (2.49) |
| 96% | 347,477 | 506,572 (1.46) | 488,647 (1.41) | 635,936 (1.83) |
| 94% | 298,319 | 319,568* (1.07) [311,269 / 319,568 / 340,467] | 491,639 (1.65) | 494,195 (1.66) |
| 92% | 269,525 | 373,607 (1.39) | 248,170* (0.92) [243,605 / 248,170 / 373,835] | 349,393 (1.30) |
| 90% | 231,850 | 300,599 (1.30) | 300,704 (1.30) | 284,127 (1.23) |
| 80% | 135,697 | 147,670 (1.09) | 152,475* (1.12) [126,223 / 152,475 / 152,553] | 152,449 (1.12) |
| 70% | 95,930 | 101,831 (1.06) | 92,273* (0.96) [92,249 / 92,273 / 92,334] | 102,236 (1.07) |
| 60% | 74,329 | 76,655 (1.03) | 76,736 (1.03) | 76,717 (1.03) |

1-bank and striped runs fall into two groups: total time close to the compute-only time (copies overlapped compute), or longer by 10-14 s, about the total load time (not overlapped). The same condition lands in either group between runs (striped 92%: 40.1 s, 39.4 s, 25.9 s), except striped 70% which was slow three times. Cause not investigated. 7-GPU does not show this in the single runs taken. Single-run cells for 1-bank and striped between 98% and 70% should be read with this in mind.

**Table C. TTFT by hit rate at 100K (new `--hit-sweep` protocol)**

128 GiB pool, 4 primed hit prompts, 50 single requests per rate with the tput selector, prefix caching off. Every hit row verified as local 0 / external 102,400 / computed 0 with one full load; every miss row as computed 102,400 with no load. `gate_pass` true, 0 failures, all four backends.

Hit-only mean TTFT (ms):

| Hit | CPU | 1-bank DMA | Striped DMA | 7-GPU DMA |
|---|---|---|---|---|
| 100% | 217.2 | 197.7 | 198.6 | 84.3 |
| 98% | 216.7 | 197.5 | 198.9 | 84.7 |
| 96% | 217.7 | 198.8 | 199.3 | 84.8 |
| 94% | 219.6 | 199.5 | 199.4 | 85.3 |
| 92% | 219.8 | 199.7 | 199.5 | 85.1 |
| 90% | 219.7 | 199.7 | 200.1 | 85.8 |
| 80% | 220.1 | 201.0 | 200.3 | 87.3 |
| 70% | 221.2 | 201.7 | 201.0 | 87.7 |
| 60% | 221.2 | 201.6 | 201.3 | 88.4 |

Mean TTFT over all 50 requests (ms; misses are 27.1-27.6 s each in every backend):

| Hit | Misses | CPU | 1-bank DMA | Striped DMA | 7-GPU DMA |
|---|---|---|---|---|---|
| 100% | 0 | 217 | 198 | 199 | 84 |
| 98% | 1 | 759 | 743 | 747 | 635 |
| 96% | 2 | 1,292 | 1,280 | 1,285 | 1,174 |
| 94% | 3 | 1,847 | 1,833 | 1,840 | 1,732 |
| 92% | 4 | 2,386 | 2,373 | 2,383 | 2,278 |
| 90% | 5 | 2,917 | 2,905 | 2,916 | 2,817 |
| 80% | 10 | 5,631 | 5,636 | 5,645 | 5,567 |
| 70% | 15 | 8,321 | 8,353 | 8,369 | 8,283 |
| 60% | 20 | 11,022 | 11,060 | 11,099 | 11,009 |

### 2g. Same runs on M-Tier built from the committed source (`HEAD` cb492c2, old gRPC protocol), kernel copy path

Built into `/tmp/mtier-verify/mtier-head` (`MTIER_HEAD=1` in `tools/run_original.sh`; server on port 50051). Logs: `logs/mtier_head/`. Warm-up on, single runs, real hits = nominal and no failed stores in all 27 throughput runs. Values are working-tree M-Tier -> committed M-Tier.

Load time by prompt length (ms): 1-bank 10K 30 -> 31, 50K 101 -> 102, 100K 195 -> 193; striped 24 -> 25, 76 -> 72, 136 -> 134; 7-GPU 18 -> 17, 41 -> 40, 71 -> 71. Prefill at 100K 27.3-27.4 s.

| Hit | 1-bank | Striped | 7-GPU |
|---|---|---|---|
| 100% | 637,310 -> 637,153 | 816,404 -> 814,775 | 2,702,535 -> 2,889,400 |
| 98% | 457,114 -> 456,542 | 526,558 -> 546,158 | 1,219,840 -> 1,227,539 |
| 96% | 358,138 -> 355,375 | 396,990 -> 408,045 | 710,369 -> 709,899 |
| 94% | 290,916 -> 292,479 | 319,855 -> 313,319 | 484,772 -> 486,025 |
| 92% | 246,690 -> 246,574 | 268,031 -> 270,253 | 367,939 -> 368,149 |
| 90% | 213,525 -> 213,043 | 227,731 -> 226,906 | 295,983 -> 296,514 |
| 80% | 127,382 -> 127,258 | 133,011 -> 132,426 | 149,713 -> 147,520 |
| 70% | 90,663 -> 90,626 | 93,638 -> 93,388 | 100,380 -> 100,218 |
| 60% | 70,193 -> 70,245 | 71,820 -> 71,624 | 75,293 -> 74,968 |

No performance difference beyond run-to-run variation. Multi-bank import worked on the committed build with the server on GPUs 1-7 and the client seeing GPUs 0-7.

Direct 50K vs sweep, and server reuse (`logs/direct_vs_sweep/`, working-tree M-Tier, three consecutive `--prompt-k 50` runs on one server without restart), load ms: CPU 115 / 113 / 115 (sweep 115); 1-bank 101 / 103 / 102 (101); striped 75 / 72 / 71 (76); 7-GPU 41 / 41 / 40 (41). No dependence on run order or server reuse.

## 3. What is established and what is not

Established by measurement:
- Loads really come from the external tier (prefix caching off; per-request token and byte checks).
- The gain is transfer bandwidth: non-transfer time is ~42 ms at 100K for every backend.
- Which GPU issues the copy decides the bandwidth: GPU 0 reading seven links tops out near
  240 GB/s; seven GPUs each writing reach 61 GB/s per link (429 GB/s standalone).
- vLLM copies with `hipMemcpyBatchAsync`; HIP runs GPU-to-GPU batch copies as a GPU kernel
  (`__amd_rocclr_copyBufferBatch`), not on the SDMA engine. "7-DMA" is a misnomer.

Not established:
- Whether the HSA copy path (CPU<->GPU, and GPU-to-GPU copies >= 2 MB) is the hardware SDMA
  engine: the driver's SDMA counters read empty on this virtualised machine.
- Output equality through X-Mem at vLLM level was checked only at 1K and 10K (26/26 first tokens equal).
- 1-bank and striped TTFT, and all throughput numbers in 2b, are single runs
  (2a was run twice and agrees within 2%).

## 4. Code state (nothing committed)

- `vllm/v1/kv_offload/xmem/worker.py`, `spec.py`: opt-in bank-GPU loads
  (`source_dma_device_offset` / `VLLM_XMEM_SOURCE_DMA_DEVICE_OFFSET`).
- `vllm/v1/kv_offload/cpu/gpu_worker.py`, `xmem/worker.py`: opt-in load warm-up
  (`VLLM_KV_OFFLOAD_WARMUP_LOAD=1`). All defaults are the previous behaviour.
- `tools/`: launcher and scripts used; `logs/`: raw logs and per-request traces.
