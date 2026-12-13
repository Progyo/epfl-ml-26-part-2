#!/bin/bash
# GPU job on Kuma (one NVIDIA L40S, 48 GB). From the repo folder, after setup.sh on Kuma:
#   sbatch scripts/scitas/kuma.sbatch python train.py
#   sbatch --array=0-4 scripts/scitas/kuma.sbatch python train.py   (5 runs; $SLURM_ARRAY_TASK_ID = 0..4)
# Students get up to 4 GPUs and 3 days per job. Output: logs/<job name>-<job id>.out.
#SBATCH --job-name=ntf-gpu
# Students: the l40s partition with the academic QOS
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
# Up to 8 cores per L40S; each core comes with 5.9 GB of memory (asking for more memory is ignored)
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

module load gcc python
source ~/venvs/ntf/bin/activate
"$@"
