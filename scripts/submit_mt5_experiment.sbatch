#!/bin/bash
# Follow-up mT5-small experiments (docs/NEXT_STEPS.md, Step 2). Same recipe as
# Baseline 2 (submit_mt5_baseline.sbatch, job 1639176): 3 epochs, batch 16, lr 3e-4,
# bf16, mT5-small, 1 GPU. Pick the experiment with EXP:
#
#   es_en_control  Spanish->English on data/raw/es_en_control (matched to CPLM in
#                  size, domain mix and length). The control for Baseline 2.
#   maya_es_rerun  Baseline 2 again, unchanged, but now also saving per-sentence test
#                  predictions (for the fertility-vs-ChrF analysis) and checking that
#                  the 4.28 BLEU / 21.87 ChrF result reproduces.
#   maya_es_src256 Baseline 2 with max source length 256 instead of 128. At 128, 22% of
#                  Maya test sources are truncated vs 5% of the same sentences in
#                  Spanish; this measures how much of the gap is plain truncation.
#
# Submit from the repo root on sol, e.g.:
#   sbatch --job-name=mt5-es-en-control --export=ALL,EXP=es_en_control  scripts/submit_mt5_experiment.sbatch
#   sbatch --job-name=mt5-maya-es-rerun --export=ALL,EXP=maya_es_rerun  scripts/submit_mt5_experiment.sbatch
#   sbatch --job-name=mt5-maya-es-src256 --export=ALL,EXP=maya_es_src256 scripts/submit_mt5_experiment.sbatch
#SBATCH --job-name=mt5-experiment
#SBATCH --account=class_cse57669240fall2026
#SBATCH --partition=general
#SBATCH --qos=class
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=%x-%j.out

set -euo pipefail

module load mamba/latest

# No pip here. Packages come from a venv built once on a login node by
# scripts/setup_sol_env.sh (same pins as Baseline 2). Installing inside each job broke
# when jobs ran in parallel (concurrent --force-reinstall into ~/.local) and when a
# compute node couldn't reach PyPI.
VENV="${MT5_VENV:-$HOME/venvs/mt5}"
if [ ! -x "$VENV/bin/python" ]; then
  echo "No venv at $VENV. Run once on a login node: bash scripts/setup_sol_env.sh" >&2
  exit 1
fi
source "$VENV/bin/activate"
python3 -c "import torch, transformers, datasets, evaluate, sacrebleu; print('torch', torch.__version__, '| transformers', transformers.__version__, '| datasets', datasets.__version__, '| evaluate', evaluate.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

cd "$SLURM_SUBMIT_DIR"

COMMON=(--epochs 3 --batch_size 16 --lr 3e-4)
case "${EXP:-}" in
  es_en_control)
    ARGS=(--data_dir data/raw/es_en_control --src_ext spanish --tgt_ext english
          --src_name Spanish --tgt_name English) ;;
  maya_es_rerun)
    ARGS=() ;;
  maya_es_src256)
    ARGS=(--max_src_len 256) ;;
  *)
    echo "Set EXP to one of: es_en_control, maya_es_rerun, maya_es_src256" >&2
    exit 1 ;;
esac

echo "EXP=$EXP  job=$SLURM_JOB_ID  node=$(hostname)"
python3 scripts/finetune_mt5.py "${COMMON[@]}" ${ARGS[@]+"${ARGS[@]}"} \
  --output_dir "results/mt5_${EXP}" \
  --metrics_out "results/mt5_${EXP}_test_metrics.json" \
  --predictions_out "results/mt5_${EXP}_test_predictions.tsv"
