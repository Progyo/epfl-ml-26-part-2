#!/bin/bash
# One-time setup on SCITAS (Jed for CPU jobs, Kuma for GPU jobs). Needs the EPFL network or VPN.
#
# 1. From your laptop, once for the whole team (data/ is not in git; the .tar.gz downloads are not needed):
#      rsync -av --exclude '*.tar.gz' data/ <gaspar>@jed.hpc.epfl.ch:/work/cs-433/network-traffic-forecast/data/
# 2. From your laptop, in the repo folder, copy the code (not the Mac-only .venv and compiled C++ file, not data/):
#      rsync -av --exclude .venv --exclude data --exclude '*.so' --exclude __pycache__ ./ <gaspar>@jed.hpc.epfl.ch:epfl-ml-26-part-2/
#    Then on the cluster (ssh <gaspar>@jed.hpc.epfl.ch):
#      cd epfl-ml-26-part-2 && bash scripts/scitas/setup.sh
#    For Kuma, run the setup there too (ssh <gaspar>@kuma.hpc.epfl.ch).
# 3. Submit jobs from the repo folder: see jed.sbatch (CPU) and kuma.sbatch (GPU).
set -e
DATA=/work/cs-433/network-traffic-forecast/data  # where step 1 put the data

module load gcc python py-virtualenv  # SCITAS stack: Python 3.11, GCC 13 (builds the simulator's C++ part)
python -m venv --system-site-packages ~/venvs/ntf
source ~/venvs/ntf/bin/activate
pip install --no-cache-dir --ignore-requires-python -e .  # pyproject asks for 3.12; the code runs on 3.11 too
[ -e data ] || ln -s "$DATA" data  # the code reads data/ in the repo folder
mkdir -p logs                      # job output goes here
echo "Ready. Submit with: sbatch scripts/scitas/jed.sbatch python main.py"
