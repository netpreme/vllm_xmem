#!/usr/bin/env bash
# usage: [MODE=cpu|xmem|both] [SRC_DMA=1] [TRACE=file] [REPEAT=n] run_original.sh LOGFILE <kvcache_benchmark.py args...>
# Runs the UNMODIFIED kvcache_benchmark.py with a fresh M-Tier server.
#   MODE     which pass of the benchmark runs (default xmem); see launcher.py
#   SRC_DMA  1: bank GPUs issue X-Mem loads. empty: compute GPU reads.
#   TRACE    optional per-request connector trace file (must not exist)
#   REPEAT   run the benchmark n times against the SAME server (no restart); extra logs are LOGFILE.r2, .r3, ...
# Paths come from experimental/env (see SETUP.md there); MTIER_ROOT / MTIER_BUILD override the M-Tier location.
set -u
S=$(dirname "$(readlink -f "$0")")
REPO=$(readlink -f "$S/../../..")
ENVDIR=$REPO/experimental/env
: "${MTIER_ROOT:=$(readlink -f "$REPO/../memory-tier-emu-framework")}"
: "${MTIER_BUILD:=$MTIER_ROOT/build}"
export MTIER_ROOT MTIER_BUILD
CFG=$ENVDIR/mtier_server.json
PORT=$(sed -n 's/.*"memory_pool_server_port": *\([0-9]*\).*/\1/p' "$CFG")
log=$1; shift
[ -e "$log" ] && { echo "refusing to overwrite $log"; exit 1; }
B=$REPO/kvcache_benchmark.py
[ "$(sha256sum $B | cut -d' ' -f1)" = 19780bfbe5c0094052e70e9bfa1af6ac63e97f84e283cafbf949058b8ee4a936 ] || { echo "benchmark changed"; exit 1; }
env -i HIP_VISIBLE_DEVICES=1,2,3,4,5,6,7 PATH=/usr/bin:/bin "$MTIER_BUILD/server/server" -c "$CFG" >"$log.server" 2>&1 &
srv=$!
stop() { kill -INT $srv 2>/dev/null; for i in $(seq 30); do kill -0 $srv 2>/dev/null || return; sleep 1; done; kill -TERM $srv 2>/dev/null; }
trap stop EXIT
for i in $(seq 150); do (echo >/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && break; sleep .2; done
for r in $(seq ${REPEAT:-1}); do
  out=$log; [ $r -gt 1 ] && out=$log.r$r
  env ${SRC_DMA:+VLLM_XMEM_SOURCE_DMA_DEVICE_OFFSET=$SRC_DMA} BENCH=$B MODE=${MODE:-xmem} TRACE=${TRACE:-} HIT_POOL_DIVISOR=${HIT_POOL_DIVISOR:-1} \
    bash "$ENVDIR/run.sh" -u "$S/launcher.py" "$@" >"$out" 2>&1
  echo "EXIT $?" >>"$out"
done
