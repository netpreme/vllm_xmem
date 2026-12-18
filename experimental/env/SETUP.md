# Experiment environment (CPU offloading vs X-Mem offloading)

Everything the experiment scripts need besides the two repositories. On the
original machine the Python environments, model cache and configs lived under
`/tmp/mtier-verify`, which is not in any repository; this directory replaces
the small files and records how the large ones were built.

## What is here

| File | Purpose |
|---|---|
| `run.sh` | Launcher: sets `HIP_VISIBLE_DEVICES`, `MTIER_LIB_PATH`, `PYTHONPATH`, `LD_PRELOAD`, `HF_HOME`, then runs the venv Python. All experiment scripts call it. |
| `runtime/` | Put on `PYTHONPATH` by `run.sh`. `sitecustomize.py` initialises AMD SMI; `vllm_platform_override.py` binds vLLM to the ROCm platform and Triton to `libamdhip64.so.7`. The two other modules load only when `MTIER_DIAG_DIR` / `MTIER_SPARSE_RESEARCH` are set (not used by these experiments). |
| `mtier_server.json` | M-Tier server config: 7 banks x 192 GB, port 50051. |
| `freeze-vllm-env.txt` | `pip freeze` of the base venv. |
| `freeze-vllm031-overlay.txt` | Packages in the overlay directory that shadows the base venv for vLLM v0.31.0. |

## Layout the scripts expect

```
<parent>/vllm_xmem                  this repository (branch v0.31.0)
<parent>/memory-tier-emu-framework  M-Tier (branch amd, commit cb492c2), built in build/
```

Overrides (environment variables, all optional):

| Variable | Default |
|---|---|
| `MTIER_ROOT` | `<parent>/memory-tier-emu-framework` |
| `MTIER_BUILD` | `$MTIER_ROOT/build` |
| `ROCM_PATH` | `/opt/rocm` |
| `XMEM_ENV_ROOT` | `/tmp/mtier-verify` |
| `XMEM_VENV` | `$XMEM_ENV_ROOT/vllm-env` |
| `XMEM_OVERLAY` | `$XMEM_ENV_ROOT/vllm031-env/lib/python3.12/site-packages` |
| `HF_HOME` | `$XMEM_ENV_ROOT/hf-cache` |

`/tmp` is lost on reboot; on a new machine point `XMEM_ENV_ROOT` at a durable
directory.

## Hardware and system

- 8 x AMD MI355X (gfx950). GPU 0 runs vLLM; GPUs 1-7 are the seven M-Tier banks.
  The M-Tier server is started with `HIP_VISIBLE_DEVICES=1,2,3,4,5,6,7`, the
  client with all eight visible.
- Ubuntu 24.04, kernel 6.8, Python 3.12.3.
- **ROCm 10.2.0 only** (`/opt/rocm` -> `/opt/rocm-10.2/core-10.2`, HIP 7.17).
  Do not use ROCm 7.2.3.

## Rebuilding on a new machine

The steps below are the commands that produced the working environment, taken
from the session history. The environment was reached after several failed
attempts, and this sequence has **not** been re-run from scratch, so expect to
fix details. `freeze-*.txt` are the ground truth for versions.

1. M-Tier (committed source, no local changes needed):

   ```
   git clone -b amd https://github.com/netpreme/memory-tier-emu-framework.git
   cd memory-tier-emu-framework && git submodule update --init
   ./install_build_prerequesites.sh
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMTIER_BACKEND=hip -DCMAKE_PREFIX_PATH=/opt/rocm
   cmake --build build --target server mtier -j16
   ```

   The SDK reads the server address from `/etc/mtier/mtier_config.txt` and
   falls back to `localhost:50051` when the file is missing, which is what
   `mtier_server.json` uses.

2. Base venv (`$XMEM_VENV`):

   ```
   python3.12 -m venv $XMEM_VENV
   $XMEM_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
     "torch[device-gfx950]==2.14.0+rocm10.2.0" \
     "torchvision[device-gfx950]==0.29.0+rocm10.2.0" \
     "torchaudio==2.11.0.3+rocm10.2.0"
   $XMEM_VENV/bin/python -m pip install uv
   $XMEM_VENV/bin/uv pip install --python $XMEM_VENV/bin/python \
     -r requirements/common.txt 'setuptools>=77.0.3,<80.0.0' setuptools-scm \
     --constraint requirements/rocm.txt
   ```

3. Overlay for vLLM v0.31.0 (`$XMEM_ENV_ROOT/vllm031-env`), which shadows a
   few packages of the base venv (see `freeze-vllm031-overlay.txt`):

   ```
   $XMEM_VENV/bin/python -m venv --system-site-packages $XMEM_ENV_ROOT/vllm031-env
   V=$XMEM_ENV_ROOT/vllm031-env/bin/python
   $V -m pip install --no-deps transformers==5.17.0 huggingface_hub==1.33.0 \
     safetensors==0.8.0 tokenizers==0.23.3 tblib==3.2.2 compressed-tensors==0.17.0 \
     setuptools==79.0.1 setuptools-scm==10.3.4 setuptools-rust Cython cmake ninja
   ```

4. Native extensions of this repository (creates `vllm/*.abi3.so`, which are
   git-ignored):

   ```
   PYTHONPATH=$XMEM_VENV/lib/python3.12/site-packages ROCM_PATH=/opt/rocm \
     VLLM_TARGET_DEVICE=rocm CMAKE_GENERATOR=Ninja CXX_STD=17 \
     $V -u -m pip install -e . --no-deps --no-build-isolation
   ```

5. Model: `Qwen/Qwen3-30B-A3B-Instruct-2507` is downloaded into `$HF_HOME` on
   first use.

## Checking the environment

```
cd experimental/external_ttft && bash ../env/run.sh test_observers.py      # no GPU; prints MOCK_NATIVE_HOOK_AND_PROOF_TESTS_PASS
experimental/results_2026-12-17/tools/probe.sh bank_probe.py OFFSET=1 WARM=1   # ~353 GB/s, data_ok True
```

Reference values on the original machine are in
`experimental/results_2026-12-17/RESULTS.md`.

## Running the experiments

One vLLM engine uses GPU 0 at a time; serialise runs (the original runs used
`flock <lockfile>`). `VLLM_KV_OFFLOAD_WARMUP_LOAD=1` removes the first-load
queue-creation cost. `ROC_P2P_SDMA_SIZE=128` selects the driver copy path
("DMA version").

```
T=experimental/results_2026-12-17/tools
# TTFT by prompt length (unmodified kvcache_benchmark.py); 7-GPU = bank GPUs issue the loads
MODE=xmem SRC_DMA=1 $T/run_original.sh out/ttft_7gpu.log    --ttft --no-prefix-caching --mtier-banks 7
MODE=xmem           $T/run_original.sh out/ttft_striped.log --ttft --no-prefix-caching --mtier-banks 7
MODE=xmem           $T/run_original.sh out/ttft_1bank.log   --ttft --no-prefix-caching --mtier-banks 1
MODE=cpu            $T/run_original.sh out/ttft_cpu.log     --ttft --no-prefix-caching --mtier-banks 7
# Throughput at one hit rate, half-pool variant, with a per-request trace
HIT_POOL_DIVISOR=2 MODE=xmem SRC_DMA=1 TRACE=out/t.trace $T/run_original.sh out/t.log --tput --no-prefix-caching --mtier-banks 7 --hit-percent 90
# TTFT by hit rate at 100K with per-request verification
python3 experimental/external_ttft/verify_gate.py --output-dir out/sweep_7gpu --backends xmem --num-banks 7 --source-dma --hit-sweep 100,98,96,94,92,90,80,70,60
```

## Note on the M-Tier version behind the recorded results

Most results in `RESULTS.md` were measured on a locally modified M-Tier (new
gRPC protocol, port 50063) that was later dropped. Section 2g repeats the
kernel-path runs on the committed M-Tier and finds no difference. The scripts
here target the committed M-Tier.
