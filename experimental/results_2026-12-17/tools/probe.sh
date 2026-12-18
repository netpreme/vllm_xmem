#!/usr/bin/env bash
# usage: probe.sh SCRIPT [ENV=VALUE ...]   e.g. probe.sh bank_probe.py OFFSET=1 WARM=1
# Starts its own M-Tier server, runs SCRIPT from this directory in the experiment environment, stops the server.
S=$(dirname "$(readlink -f "$0")"); REPO=$(readlink -f "$S/../../.."); ENVDIR=$REPO/experimental/env
: "${MTIER_ROOT:=$(readlink -f "$REPO/../memory-tier-emu-framework")}"; : "${MTIER_BUILD:=$MTIER_ROOT/build}"; export MTIER_ROOT MTIER_BUILD
CFG=$ENVDIR/mtier_server.json; PORT=$(sed -n 's/.*"memory_pool_server_port": *\([0-9]*\).*/\1/p' "$CFG")
script=$1; shift
env -i HIP_VISIBLE_DEVICES=1,2,3,4,5,6,7 PATH=/usr/bin:/bin "$MTIER_BUILD/server/server" -c "$CFG" >/dev/null 2>&1 &
p=$!; trap "kill -INT $p 2>/dev/null; sleep 2; kill -TERM $p 2>/dev/null" EXIT
for i in $(seq 100); do (echo >/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && break; sleep .2; done
env "$@" timeout 240 bash "$ENVDIR/run.sh" "$S/$script" 2>&1 | grep -vE 'torch/_|^INFO|^WARNING' | tail -40
