#!/bin/bash
#SBATCH --job-name=pi05_libero_sbs
#SBATCH --partition=base_suma_rtx3090,dell_rtx3090,suma_rtx4090,suma_a6000,gigabyte_a6000,gigabyte_a5000,asus_a5000,tyan_a6000,asus_6000ada
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/euijinrnd/workspace/hri-course/logs/slurm_%j.out
#
# pi0.5-LIBERO server + side-by-side 2-object clients (scripts/run_sbs_clients.sh) in one job.
# Usage: NAME=<run name> SIDES="target_left" PROMPT_TEMPLATE="pick up the {side} object and place it in the basket" \
#        NTRIALS=25 sbatch run_sbs_eval.sbatch
set -uo pipefail
source /home/euijinrnd/workspace/hri-course/env.sh
JOBID=${SLURM_JOB_ID:-local$$}
PORT=$((20000 + JOBID % 20000))
OUT=$HRI_ROOT/outputs/${NAME:-sbs}_${JOBID}
mkdir -p "$OUT"
echo "[job] host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES port=$PORT out=$OUT"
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
SIDES="${SIDES:-target_left target_right}" PROMPT_TEMPLATE="${PROMPT_TEMPLATE:-}" \
  $HRI_ROOT/scripts/run_sbs_clients.sh "$PORT" "$OUT" "${NTRIALS:-25}" "${NCLIENTS:-5}"
