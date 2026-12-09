#!/bin/bash
# One-time setup on an ASU RC `sol` LOGIN node: a dedicated virtualenv for the mT5 jobs.
#
# Why: installing packages inside each Slurm job (as submit_mt5_baseline.sbatch does)
# breaks when jobs run in parallel -- concurrent `pip install --user --force-reinstall`
# into the same ~/.local deleted each other's files (jobs 3489711/3489712/3489908) --
# and compute nodes can't always reach PyPI (job 3489710). Install once here; jobs then
# only activate the env. User site-packages (~/.local) are ignored inside the venv.
#
# Usage (from the repo root on sol):  bash scripts/setup_sol_env.sh
set -euo pipefail

VENV="${MT5_VENV:-$HOME/venvs/mt5}"
module load mamba/latest

if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install --quiet --upgrade pip
# transformers/datasets/evaluate: pinned to the Baseline 2 versions (job 1639176).
# torch: pinned to the version installed on sol for these runs.
"$VENV/bin/pip" install --quiet \
  torch==2.15.0 transformers==4.53.2 datasets==4.8.4 evaluate==0.4.6 \
  sacrebleu sentencepiece accelerate protobuf tiktoken

"$VENV/bin/python" -c "import torch, transformers, datasets, evaluate, sacrebleu; print('OK torch', torch.__version__, '| transformers', transformers.__version__, '| datasets', datasets.__version__, '| evaluate', evaluate.__version__)"
"$VENV/bin/pip" freeze > "$VENV/requirements.lock.txt"
echo "Environment ready at $VENV (lock file: $VENV/requirements.lock.txt)"
