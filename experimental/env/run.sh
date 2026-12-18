#!/usr/bin/env bash
# Runs a Python script in the experiment environment (ROCm 10.2, vLLM v0.31.0 + X-Mem).
# usage: run.sh [python args...]
# Every path can be overridden from the environment; see SETUP.md.
set -euo pipefail
ENVDIR=$(dirname "$(readlink -f "$0")")
REPO=$(readlink -f "$ENVDIR/../..")
: "${ROCM_PATH:=/opt/rocm}"
: "${MTIER_ROOT:=$(readlink -f "$REPO/../memory-tier-emu-framework")}"
: "${MTIER_BUILD:=$MTIER_ROOT/build}"
: "${XMEM_ENV_ROOT:=/tmp/mtier-verify}"
: "${XMEM_VENV:=$XMEM_ENV_ROOT/vllm-env}"
: "${XMEM_OVERLAY:=$XMEM_ENV_ROOT/vllm031-env/lib/python3.12/site-packages}"
: "${HF_HOME:=$XMEM_ENV_ROOT/hf-cache}"
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
MTIER_LIB_PATH=$MTIER_BUILD/mtier_sdk/libmtier.so
PYTHONPATH=$ROCM_PATH/share/amd_smi:$MTIER_ROOT/python:$REPO:$XMEM_OVERLAY:$ENVDIR/runtime
LD_PRELOAD=$ROCM_PATH/lib/libamdhip64.so.7
export HF_HOME HIP_VISIBLE_DEVICES MTIER_LIB_PATH PYTHONPATH LD_PRELOAD
exec "$XMEM_VENV/bin/python" "$@"
