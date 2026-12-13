#!/bin/bash
# A run longer than the time limit, as a chain of N jobs: each starts when the previous one ends (also when it is
# stopped at its time limit). The program must save checkpoints, resume from the latest one when it starts, and
# exit straight away if training is already done. From the repo folder:
#   bash scripts/scitas/chain.sh 4 scripts/scitas/kuma.sbatch python train.py        (4 x up to 4 h)
#   bash scripts/scitas/chain.sh 3 --time=3-00:00:00 scripts/scitas/kuma.sbatch python train.py
# Cancel the whole chain with: scancel <each job id it printed>  (or scancel -u $USER for all your jobs)
set -e
links=$1
shift
id=$(sbatch --parsable "$@")
echo "job 1: $id"
for i in $(seq 2 "$links"); do
    id=$(sbatch --parsable --dependency=afterany:"$id" "$@")
    echo "job $i: $id (waits for the one before)"
done
