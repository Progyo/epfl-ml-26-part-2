#!/bin/bash
# One GPU job of the forecasting part per array task: task i runs the i-th job of `python main.py forecast ids`
# (counting from 0), skipping it when it has finished already.
# Example:
#
#   sbatch --array=0-90 scripts/slurm/gpu.sbatch           # every job (the study, Abilene checks, RL forecast inputs)
#   sbatch --array=88-90 scripts/slurm/gpu.sbatch          # only the RL forecast inputs (ids 132-134)
#
# Output: logs/<job name>-<array job id>_<task>.out, and logs/forecast/<id>-<name>.log.
#SBATCH --job-name=ntf-gpu
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail

module load gcc python
source "${VENV:-venv/forecasting}/bin/activate"

id=$(python main.py forecast ids | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
[ -n "$id" ] || { echo "forecast has no job at index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }
echo "[$(date -u +%FT%TZ)] forecast job $id on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader)"
python main.py forecast train "$id"
echo "[$(date -u +%FT%TZ)] done"
