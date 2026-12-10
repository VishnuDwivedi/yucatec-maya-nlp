#!/bin/bash
# Follow-up mT5-small experiments (docs/EXPERIMENT_LOG.md, Step 2). Same recipe as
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
# Step 3 (more data / register coverage). Each model is tested on BOTH the CPLM test set
# and the held-out-context YUA-ES-CCC test set; outputs are results/mt5_<EXP>_<cplm|ccc>_*:
#   s3_cplm_only   trained on CPLM only (= Baseline 2 recipe), evaluated on both tests.
#   s3_ccc_only    trained on the YUA-ES-CCC context split only.
#   s3_combined    trained on CPLM + CCC (data/raw/combined_cplm_ccc, 22,318 pairs).
#
# Step 4 (model-side interventions). All fine-tune on the Step 3 combined data with the same
# recipe and are tested on both test sets; compare against s3_combined.
#   s4_cpt          continued pretraining of mT5-small on Maya train text (span corruption,
#                   10 epochs), then fine-tune.
#   s4_tokext       mT5 vocabulary extended with Maya subwords whose pieces may span the
#                   glottal stop (Maya tokens/word 3.21 -> 1.34 on CPLM dev), then fine-tune.
#   s4_tokext_std   same, but default SentencePiece script splitting (no pieces across the
#                   apostrophe; 3.21 -> 2.29). Isolates the glottal-stop effect.
#   s4_tokext_cpt   glottal-aware extended vocabulary + continued pretraining + fine-tune.
#   s4_nllb         NLLB-200-distilled-600M fine-tuned instead of mT5 (lr 1e-4, a standard
#                   NLLB fine-tuning rate). Yucatec Maya has no NLLB language code; quy_Latn
#                   is used as a placeholder source tag.
#   s5_mt5_base     mT5-base (580M, ~NLLB-600M's size) with the unchanged mT5 recipe: size
#                   control for s4_nllb. If it stays near mT5-small, size does not explain
#                   NLLB's lead.
#
# Optional SEED=<int> (exported like EXP): training seed for fine-tuning (and continued
# pretraining); outputs then get a _seed<SEED> suffix. Unset = seed 42, the original runs.
#
# Submit from the repo root on sol, e.g.:
#   sbatch --job-name=mt5-es-en-control --export=ALL,EXP=es_en_control  scripts/submit_mt5_experiment.sbatch
#   sbatch --job-name=mt5-maya-es-rerun --export=ALL,EXP=maya_es_rerun  scripts/submit_mt5_experiment.sbatch
#   sbatch --job-name=mt5-maya-es-src256 --export=ALL,EXP=maya_es_src256 scripts/submit_mt5_experiment.sbatch
#   for e in s3_cplm_only s3_ccc_only s3_combined; do sbatch --job-name=mt5-$e --export=ALL,EXP=$e scripts/submit_mt5_experiment.sbatch; done
#   for e in s4_cpt s4_tokext s4_tokext_std s4_tokext_cpt s4_nllb; do sbatch --job-name=mt5-$e --export=ALL,EXP=$e scripts/submit_mt5_experiment.sbatch; done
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
SEED_ARGS=(); TAG_SUFFIX=""
if [ -n "${SEED:-}" ]; then SEED_ARGS=(--seed "$SEED"); TAG_SUFFIX="_seed${SEED}"; fi
BOTH_TESTS=(--test_sets cplm=data/raw/cplm_maya_spanish ccc=data/raw/yua_es_ccc_split)
MULTI_TEST=0
# Intermediate models (several GB each) go outside the repo, one dir per job.
MODELS="$HOME/models/${EXP:-none}_${SLURM_JOB_ID}"
COMBINED=(--data_dir data/raw/combined_cplm_ccc "${BOTH_TESTS[@]}")
case "${EXP:-}" in
  es_en_control)
    ARGS=(--data_dir data/raw/es_en_control --src_ext spanish --tgt_ext english
          --src_name Spanish --tgt_name English) ;;
  maya_es_rerun)
    ARGS=() ;;
  maya_es_src256)
    ARGS=(--max_src_len 256) ;;
  s3_cplm_only)
    ARGS=(--data_dir data/raw/cplm_maya_spanish "${BOTH_TESTS[@]}"); MULTI_TEST=1 ;;
  s3_ccc_only)
    ARGS=(--data_dir data/raw/yua_es_ccc_split "${BOTH_TESTS[@]}"); MULTI_TEST=1 ;;
  s3_combined)
    ARGS=(--data_dir data/raw/combined_cplm_ccc "${BOTH_TESTS[@]}"); MULTI_TEST=1 ;;
  s4_cpt)
    python3 scripts/pretrain_mt5_maya.py --model_id google/mt5-small --out_dir "$MODELS/cpt" ${SEED:+--seed "$SEED"}
    ARGS=(--model_id "$MODELS/cpt" "${COMBINED[@]}"); MULTI_TEST=1 ;;
  s4_tokext)
    python3 scripts/extend_mt5_vocab.py --glottal_in_pieces --tok_out "$MODELS/tok" \
      --model_out "$MODELS/ext" --stats_out "results/tokenizer_extension_stats_${EXP}.json"
    ARGS=(--model_id "$MODELS/ext" "${COMBINED[@]}"); MULTI_TEST=1 ;;
  s4_tokext_std)
    python3 scripts/extend_mt5_vocab.py --tok_out "$MODELS/tok" \
      --model_out "$MODELS/ext" --stats_out "results/tokenizer_extension_stats_${EXP}.json"
    ARGS=(--model_id "$MODELS/ext" "${COMBINED[@]}"); MULTI_TEST=1 ;;
  s4_tokext_cpt)
    python3 scripts/extend_mt5_vocab.py --glottal_in_pieces --tok_out "$MODELS/tok" \
      --model_out "$MODELS/ext" --stats_out "results/tokenizer_extension_stats_${EXP}.json"
    python3 scripts/pretrain_mt5_maya.py --model_id "$MODELS/ext" --out_dir "$MODELS/ext_cpt"
    ARGS=(--model_id "$MODELS/ext_cpt" "${COMBINED[@]}"); MULTI_TEST=1 ;;
  s4_nllb)
    COMMON=(--epochs 3 --batch_size 16 --lr 1e-4)
    ARGS=(--model_id facebook/nllb-200-distilled-600M --nllb_src_lang quy_Latn --nllb_tgt_lang spa_Latn
          "${COMBINED[@]}"); MULTI_TEST=1 ;;
  s5_mt5_base)
    ARGS=(--model_id google/mt5-base "${COMBINED[@]}"); MULTI_TEST=1 ;;
  *)
    echo "Set EXP to one of: s5_mt5_base, es_en_control, maya_es_rerun, maya_es_src256, s3_cplm_only, s3_ccc_only, s3_combined, s4_cpt, s4_tokext, s4_tokext_std, s4_tokext_cpt, s4_nllb" >&2
    exit 1 ;;
esac

echo "EXP=$EXP  job=$SLURM_JOB_ID  node=$(hostname)"
if [ "$MULTI_TEST" = 1 ]; then
  OUT_TAG="${EXP}${TAG_SUFFIX}_{test}"   # finetune_mt5.py replaces {test} with each test-set name
else
  OUT_TAG="${EXP}${TAG_SUFFIX}"
fi
python3 scripts/finetune_mt5.py "${COMMON[@]}" ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} ${ARGS[@]+"${ARGS[@]}"} \
  --output_dir "results/mt5_${EXP}${TAG_SUFFIX}" \
  --metrics_out "results/mt5_${OUT_TAG}_test_metrics.json" \
  --predictions_out "results/mt5_${OUT_TAG}_test_predictions.tsv"

# Intermediate models (continued-pretrained / vocabulary-extended) are only needed by this job.
rm -rf "$MODELS"
