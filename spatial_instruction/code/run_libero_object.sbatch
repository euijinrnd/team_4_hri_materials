#!/bin/bash
#SBATCH --job-name=pi05_libero_obj
#SBATCH --partition=base_suma_rtx3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/home/euijinrnd/workspace/hri-course/logs/slurm_%j.out
#
# pi0.5-LIBERO policy server + LIBERO-Object rollout client in one job (1 GPU).
# Usage:
#   sbatch run_libero_object.sbatch                       # smoke: 1 trial/task (10 episodes)
#   NTRIALS=50 sbatch run_libero_object.sbatch            # full eval (500 episodes)
#   SUITE=libero_spatial NTRIALS=5 sbatch run_libero_object.sbatch

set -uo pipefail
source /home/euijinrnd/workspace/hri-course/env.sh

NTRIALS=${NTRIALS:-1}
SUITE=${SUITE:-libero_object}
JOBID=${SLURM_JOB_ID:-local$$}
PORT=$((20000 + JOBID % 20000))   # per-job port to avoid clashes on shared nodes
OUT=$HRI_ROOT/outputs/${SUITE}_${JOBID}
mkdir -p "$OUT"

echo "[job] host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES port=$PORT suite=$SUITE ntrials=$NTRIALS out=$OUT"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

# ---- policy server (openpi venv, py3.11, JAX) ----
cd "$OPENPI_ROOT"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6   # leave GPU memory for MuJoCo EGL rendering
.venv/bin/python scripts/serve_policy.py --env LIBERO --port "$PORT" > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT

# wait until the server is listening (model load can take a few minutes)
for i in $(seq 1 120); do
  if ! kill -0 $SERVER_PID 2>/dev/null; then echo "[job] server died"; tail -50 "$OUT/server.log"; exit 1; fi
  if (echo > /dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then echo "[job] server up after $((i*5))s"; break; fi
  sleep 5
done

# ---- LIBERO client (py3.8 venv, MuJoCo EGL; falls back to osmesa) ----
CLIENT_PY=examples/libero/.venv/bin/python
export PYTHONPATH=${PYTHONPATH:-}:$OPENPI_ROOT/third_party/libero
# Probe and client both run with CUDA_VISIBLE_DEVICES unset so EGL device enumeration is identical
# (robosuite skips its MUJOCO_EGL_DEVICE_ID-in-CUDA_VISIBLE_DEVICES assert when CVD is empty;
#  the client itself needs no CUDA).
EGL_IDX=$(env -u CUDA_VISIBLE_DEVICES PYOPENGL_PLATFORM=egl $CLIENT_PY -I $HRI_ROOT/scripts/probe_egl.py 2>/dev/null | tail -1)
if [[ "$EGL_IDX" =~ ^[0-9]+$ ]] && [ "$EGL_IDX" -ge 0 ]; then
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$EGL_IDX
else
  echo "[job] EGL unavailable (probe=$EGL_IDX), falling back to osmesa"
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
fi
echo "[job] client render: MUJOCO_GL=$MUJOCO_GL EGL_IDX=$EGL_IDX"
env -u CUDA_VISIBLE_DEVICES $CLIENT_PY examples/libero/main.py \
  --args.host 127.0.0.1 --args.port "$PORT" \
  --args.task-suite-name "$SUITE" \
  --args.num-trials-per-task "$NTRIALS" \
  --args.video-out-path "$OUT/videos" 2>&1 | tee "$OUT/client.log"
CLIENT_RC=${PIPESTATUS[0]}

echo "[job] client exit code: $CLIENT_RC"
grep -E "Total success rate|Total episodes" "$OUT/client.log"
exit $CLIENT_RC
