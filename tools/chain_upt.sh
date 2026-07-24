#!/usr/bin/env bash
# Wait for the GAOT overnight run to exit, then train UPT on the freed GPU.
#
# Written as a file rather than an inline `bash -c` so the quoting is unambiguous - an
# unattended overnight chain is a bad place to discover a collapsed newline.
#
# Usage: tools/chain_upt.sh <pid-to-wait-for>
set -u

PYTHON=/home/tsteindl/miniconda3/envs/airfoil_challenge/bin/python
REPO=/home/tsteindl/Programming/airfoil_challenge
WAIT_PID="${1:?usage: chain_upt.sh <pid>}"

cd "$REPO" || exit 1

echo "[chain] waiting for pid $WAIT_PID (GAOT overnight run) at $(date -Is)"
while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 60
done
echo "[chain] pid $WAIT_PID exited at $(date -Is); GPU is free"

# let the GPU drain before allocating again
sleep 20

echo "[chain] starting UPT run"
"$PYTHON" tools/train_upt.py
echo "[chain] UPT run finished at $(date -Is) with exit code $?"
