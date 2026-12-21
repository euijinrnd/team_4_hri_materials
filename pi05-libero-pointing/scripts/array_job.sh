#!/bin/bash
# Slurm array: one task per line of a job file. From the repository root:
#   mkdir -p logs && sbatch --array=0-35%8 scripts/array_job.sh jobs/main.txt
#SBATCH -J pointing
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 6:00:00
#SBATCH -o logs/%x_%A_%a.out
cd "$SLURM_SUBMIT_DIR" || exit 1
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "${1:-jobs/main.txt}")
[ -n "$LINE" ] || { echo "no job on line $((SLURM_ARRAY_TASK_ID+1))"; exit 1; }
IFS='|' read -ra CL <<< "$LINE"
exec bash scripts/run_job.sh "${CL[@]}"
