#!/bin/bash
# One CPU job of a part (rl or hypnos) per array task: task i runs the i-th job of `python main.py <part> ids`
# (counting from 0), skipping it when it has finished already, so resubmitting reruns only what did not finish. 
# Example commands:
#
#   sbatch --array=0-944 scripts/slurm/cpu.sbatch rl                                     # the 945 MLP runs
#   sbatch --array=945-956 --cpus-per-task=2 --time=22:00:00 scripts/slurm/cpu.sbatch rl # the 12 GATv2 runs
#   sbatch --array=0-39 --time=04:00:00 scripts/slurm/cpu.sbatch hypnos
#
# Each RL run trains for at most 14 hours (20 for GATv2, whose updates run twice as fast on 2 CPUs), then tests.
# Output: logs/<job name>-<array job id>_<task>.out, and logs/<part>/<id>-<name>.log.
#SBATCH --job-name=ntf-cpu
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
part=${1:?usage: sbatch --array=... scripts/slurm/cpu.sbatch rl|hypnos}

module load gcc python
source "${VENV:-venv/rl}/bin/activate"
cpus=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=$cpus MKL_NUM_THREADS=$cpus OPENBLAS_NUM_THREADS=$cpus

id=$(python main.py "$part" ids | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
[ -n "$id" ] || { echo "$part has no job at index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }
echo "[$(date -u +%FT%TZ)] $part job $id on $(hostname), $cpus CPUs"
python main.py "$part" train "$id"
echo "[$(date -u +%FT%TZ)] done"
