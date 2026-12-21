#!/bin/bash
# Usage (from the repository root): bash scripts/run_job.sh "<client args 1>" ["<client args 2>" ...]
# Starts one policy server on the current GPU and runs each argument string as a parallel evaluation client.
# OPENPI_DIR (default ./openpi) is the patched openpi clone; CKPT_DIR optionally overrides the checkpoint location.
set -u
ROOT=${SLURM_SUBMIT_DIR:-$PWD}
cd "$ROOT" || exit 1
OP=$(realpath "${OPENPI_DIR:-openpi}")
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export PYTHONPATH=$OP/third_party/libero
PORT=${PORT:-$((20000 + RANDOM % 20000))}
ID=${SLURM_JOB_ID:-local_$$}
LOG=logs/server_$ID.log
mkdir -p logs

"$OP/.venv/bin/python" scripts/serve_point.py --port $PORT ${CKPT_DIR:+--ckpt-dir "$CKPT_DIR"} > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
until grep -q "serving on" "$LOG"; do
  kill -0 $SRV 2>/dev/null || { echo "server died, see $LOG"; tail -20 "$LOG"; exit 1; }
  sleep 5
done
sleep 5

PIDS=()
k=0
for a in "$@"; do
  k=$((k+1))
  "$OP/examples/libero/.venv/bin/python" scripts/eval_point.py --port $PORT $a > logs/client_${ID}_$k.log 2>&1 &
  PIDS+=($!)
done
rc=0
for p in "${PIDS[@]}"; do wait $p || rc=1; done
echo "done rc=$rc"
exit $rc
