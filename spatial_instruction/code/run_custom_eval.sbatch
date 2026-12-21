#!/bin/bash
#SBATCH --job-name=pi05_libero_custom
#SBATCH --partition=base_suma_rtx3090,dell_rtx3090,suma_rtx4090,suma_a6000,gigabyte_a6000,gigabyte_a5000,asus_a5000,tyan_a6000,asus_6000ada
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/home/euijinrnd/workspace/hri-course/logs/slurm_%j.out
#
# pi0.5-LIBERO server + NCLIENTS parallel sim clients on custom BDDL tasks (1 GPU).
# Usage:
#   BDDL_DIR=custom_tasks/libero_object_2obj NTRIALS=50 sbatch run_custom_eval.sbatch

set -uo pipefail
source /home/euijinrnd/workspace/hri-course/env.sh

BDDL_DIR=$(realpath "$HRI_ROOT/${BDDL_DIR:-custom_tasks/libero_object_2obj}")
NTRIALS=${NTRIALS:-50}
NCLIENTS=${NCLIENTS:-5}
NAME=${NAME:-$(basename "$BDDL_DIR")}
JOBID=${SLURM_JOB_ID:-local$$}
PORT=$((20000 + JOBID % 20000))
OUT=$HRI_ROOT/outputs/${NAME}_${JOBID}
mkdir -p "$OUT"
NTASKS=$(ls "$BDDL_DIR"/*.bddl | wc -l)
echo "[job] host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES port=$PORT bddl=$BDDL_DIR ntasks=$NTASKS ntrials=$NTRIALS nclients=$NCLIENTS out=$OUT"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

cd "$OPENPI_ROOT"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
.venv/bin/python scripts/serve_policy.py --env LIBERO --port "$PORT" > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT
for i in $(seq 1 120); do
  if ! kill -0 $SERVER_PID 2>/dev/null; then echo "[job] server died"; tail -50 "$OUT/server.log"; exit 1; fi
  if (echo > /dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then echo "[job] server up after $((i*5))s"; break; fi
  sleep 5
done

CLIENT_PY=$OPENPI_ROOT/examples/libero/.venv/bin/python
export PYTHONPATH=${PYTHONPATH:-}:$OPENPI_ROOT/third_party/libero
EGL_IDX=$(env -u CUDA_VISIBLE_DEVICES PYOPENGL_PLATFORM=egl $CLIENT_PY -I $HRI_ROOT/scripts/probe_egl.py 2>/dev/null | tail -1)
if [[ "$EGL_IDX" =~ ^[0-9]+$ ]]; then
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$EGL_IDX
else
  echo "[job] EGL unavailable, falling back to osmesa"; export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
fi
echo "[job] client render: MUJOCO_GL=$MUJOCO_GL EGL_IDX=$EGL_IDX"

# round-robin task split across clients
PIDS=()
for c in $(seq 0 $((NCLIENTS-1))); do
  IDS=$(seq $c $NCLIENTS $((NTASKS-1)) | paste -sd,)
  [ -z "$IDS" ] && continue
  env -u CUDA_VISIBLE_DEVICES $CLIENT_PY $HRI_ROOT/scripts/eval_libero_custom.py \
    --bddl-dir "$BDDL_DIR" --task-ids "$IDS" --num-trials "$NTRIALS" \
    --host 127.0.0.1 --port "$PORT" --out "$OUT" --tag "c$c" > "$OUT/client_c$c.log" 2>&1 &
  PIDS+=($!)
  echo "[job] client c$c tasks=$IDS pid=$!"
done
RC=0
for p in "${PIDS[@]}"; do wait $p || RC=1; done
echo "[job] clients finished rc=$RC"
python3 -I $HRI_ROOT/scripts/summarize_results.py "$OUT" "$NAME (job $JOBID, $NTRIALS trials/task)"
exit $RC
