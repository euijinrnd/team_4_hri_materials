#!/bin/bash
# Run side-by-side 2-object eval clients against an already-running policy server on this node.
# Usage (inside a job allocation): run_sbs_clients.sh <port> <out_dir> [trials_per_side=25] [nclients=5]
# Env: SIDES="target_left target_right" (subset ok), PROMPT_TEMPLATE="" (e.g. "pick up the {side} object and place it in the basket")
set -uo pipefail
source /home/euijinrnd/workspace/hri-course/env.sh
PORT=$1; OUT=$2; NT=${3:-25}; NC=${4:-5}
SBS=$HRI_ROOT/custom_tasks/libero_object_2obj_sbs
mkdir -p "$OUT"
CLIENT_PY=$OPENPI_ROOT/examples/libero/.venv/bin/python
export PYTHONPATH=$OPENPI_ROOT/third_party/libero
EGL_IDX=$(env -u CUDA_VISIBLE_DEVICES PYOPENGL_PLATFORM=egl $CLIENT_PY -I $HRI_ROOT/scripts/probe_egl.py 2>/dev/null | tail -1)
if [[ "$EGL_IDX" =~ ^[0-9]+$ ]]; then export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$EGL_IDX
else export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa; fi
SIDES=${SIDES:-target_left target_right}
PROMPT_TEMPLATE=${PROMPT_TEMPLATE:-}
echo "[sbs] host=$(hostname) port=$PORT out=$OUT trials/side=$NT sides=[$SIDES] prompt_template=[$PROMPT_TEMPLATE] render=$MUJOCO_GL/$EGL_IDX"
PIDS=()
for c in $(seq 0 $((NC-1))); do
  IDS=$(seq $c $NC 9 | paste -sd,)
  ( for v in $SIDES; do
      # distinct init seeds per side so the two variants don't share jitter samples
      base=100000; [ $v = target_right ] && base=200000
      env -u CUDA_VISIBLE_DEVICES $CLIENT_PY $HRI_ROOT/scripts/eval_libero_custom.py \
        --bddl-dir "$SBS/$v" --task-ids "$IDS" --num-trials "$NT" --init-seed-base $base \
        --host 127.0.0.1 --port "$PORT" --out "$OUT" --tag "c${c}_$v" --prompt-template "$PROMPT_TEMPLATE"
    done ) > "$OUT/client_c$c.log" 2>&1 &
  PIDS+=($!); echo "[sbs] client c$c tasks=$IDS pid=$!"
done
RC=0; for p in "${PIDS[@]}"; do wait $p || RC=1; done
echo "[sbs] clients finished rc=$RC"
python3 -I $HRI_ROOT/scripts/summarize_results.py "$OUT" "LIBERO-Object 2-object side-by-side ($NT trials/side/task; sides=$SIDES; prompt=${PROMPT_TEMPLATE:-object name})"
exit $RC
