#!/usr/bin/env bash
# Creates the Python environment for one part of the project in venv/<part>, with uv,
# Python 3.13 and the pinned packages of requirements/<part>.txt, plus the ntf package and the simulator's C++
# backend (compiled on first import; needs a C++ compiler):
#
#   bash scripts/setup.sh forecasting    # GPU machine: forecasting study, RL forecast inputs (Chronos-2, TTM)
#   bash scripts/setup.sh rl             # CPU machine: RL sweep, Hypnos evaluations, results, the map
#   source venv/<part>/bin/activate
#
# Run `module load gcc python` first (scripts/slurm does too).
set -euo pipefail
cd "$(dirname "$0")/.."
part=${1:?usage: bash scripts/setup.sh forecasting|rl}
[ -f "requirements/$part.txt" ] || { echo "no requirements/$part.txt" >&2; exit 2; }

export PATH="$HOME/.local/bin:$PATH"  # where the uv installer puts uv
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

venv=venv/$part
[ -x "$venv/bin/python" ] || uv venv --python 3.13 "$venv"
backend=()
if [ "$part" = rl ] && [ "$(uname)" = Linux ]; then
  backend=(--torch-backend cpu)  # the CPU build of torch, as on Jed
fi
uv pip install --python "$venv/bin/python" "${backend[@]}" -r "requirements/$part.txt"
uv pip install --python "$venv/bin/python" --no-deps -e .
if [ "$part" = forecasting ]; then
  # granite-tsfm (TTM) pins torch < 2.12 but runs on torch 2.15, so it comes without its dependencies (those it needs
  # are in requirements/forecasting.txt).
  uv pip install --python "$venv/bin/python" --no-deps granite-tsfm==0.3.12
fi
"$venv/bin/python" - <<'PY'
import torch
from ntf.simulator import fast  # compiles the C++ backend on first import
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA GPU"
print(f"torch {torch.__version__} ({gpu}); simulator backend: {'C++' if fast.lib is not None else 'numpy'}")
PY
echo "ready: source $venv/bin/activate"
