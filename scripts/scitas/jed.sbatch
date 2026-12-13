#!/bin/bash
# CPU job on Jed. From the repo folder, after setup.sh:
#   sbatch scripts/scitas/jed.sbatch python main.py
#   sbatch --time=2-00:00:00 scripts/scitas/jed.sbatch python train.py      (longer limit, up to 7 days)
#   sbatch --array=0-9 scripts/scitas/jed.sbatch python train.py            (10 runs at once; each one sees
#                                                                             its number in $SLURM_ARRAY_TASK_ID)
# Output: logs/<job name>-<job id>.out. Check with: squeue -u $USER. Cancel with: scancel <job id>.
#SBATCH --job-name=ntf
# Students use the academic partition on Jed
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
# The simulator uses one core; each core comes with 7 GB of memory
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

module load gcc python
source ~/venvs/ntf/bin/activate
"$@"
