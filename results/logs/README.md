# Slurm job logs

Raw `.out` logs from the Baseline 2 (mT5 fine-tuning) debugging cycle on ASU
Research Computing's `sol` cluster, kept as the provenance trail behind the
BLEU/ChrF numbers in `results/mt5_maya_es_test_metrics.json` and the report.

Expected files (named `mt5-maya-es-<job_id>.out`, matching the
`#SBATCH --output=%x-%j.out` pattern in `scripts/submit_mt5_baseline.sbatch`):

| Job ID    | Outcome | Issue |
|-----------|---------|-------|
| 1635501   | FAILED  | `ModuleNotFoundError: No module named 'tiktoken'` |
| 1636795   | FAILED  | `Seq2SeqTrainer.__init__()` got unexpected keyword `tokenizer` (API renamed to `processing_class`) |
| 1637843   | COMPLETED (invalid) | Ran to completion but produced `NaN` loss / 0.0 BLEU-ChrF (fp16 instability) |
| 1638583   | FAILED  | `Seq2SeqTrainingArguments.__init__()` got unexpected keyword `warmup_ratio` (unpinned `transformers` drift) |
| 1639176   | COMPLETED (valid) | Real result: BLEU 4.28, ChrF 21.87 |

To add a log: copy it from `sol` (e.g. `scp vdwived2@sol.asu.edu:~/yucatec-maya-nlp/mt5-maya-es-1639176.out .`)
into this directory under the name above, then commit it.

## Follow-up experiments (2026-12-09, `scripts/submit_mt5_experiment.sbatch`)

| Job ID  | EXP | Outcome |
|---------|-----|---------|
| 3489710 | es_en_control  | FAILED: compute node couldn't reach PyPI (`dill`); `set -e` aborted the job |
| 3489711 | maya_es_rerun  | FAILED: concurrent `pip --force-reinstall` into shared `~/.local` (OSError) |
| 3489712 | maya_es_src256 | CANCELLED: same pip race, stopped before results |
| 3489908 | es_en_control  | CANCELLED: same pip race, stopped before results |
| 3490511 | es_en_control  | COMPLETED, but control corpus v1 was invalid (duplicate English Bibles); results kept as `*_v1_*` |
| 3490512 | maya_es_rerun  | COMPLETED (valid): BLEU 4.38 / ChrF 21.96 |
| 3490513 | maya_es_src256 | COMPLETED (valid): BLEU 5.16 / ChrF 24.24 |
| 3491607 | es_en_control  | CANCELLED before start: sol checkout was still on the v1 corpus |
| 3491642 | es_en_control  | COMPLETED (valid, corpus v2): BLEU 27.67 / ChrF 48.93 |
| 3494672 | s3_cplm_only   | COMPLETED (valid): CPLM test ChrF 22.01, CCC test ChrF 12.52 (Trainer) |
| 3494673 | s3_ccc_only    | COMPLETED (valid): CPLM test ChrF 8.28, CCC test ChrF 25.66 (Trainer) |
| 3494674 | s3_combined    | COMPLETED (valid): CPLM test ChrF 22.42, CCC test ChrF 25.67 (Trainer) |
| 3510241 | s4_cpt         | COMPLETED (valid): continued pretraining + fine-tune |
| 3510247 | s4_tokext      | COMPLETED (valid): glottal-aware Maya vocabulary extension |
| 3510250 | s4_tokext_std  | COMPLETED (valid): default Maya vocabulary extension |
| 3510252 | s4_tokext_cpt  | COMPLETED (valid): glottal-aware extension + continued pretraining |
| 3510258 | s4_nllb        | COMPLETED (valid): NLLB-200-distilled-600M fine-tune |
| 3530930 | s5_mt5_base    | COMPLETED (valid): mT5-base size control |
| 3532272-3532277 | seed replicates | FAILED: sol home dir full (kept checkpoints); resubmitted |
| 3560774, 3560776 | s3_combined SEED=7/13 | COMPLETED (valid) |
| 3560777, 3560778 | s4_cpt SEED=7/13 | COMPLETED (valid) |
| 3560779, 3560780 | s4_nllb SEED=7/13 | COMPLETED (valid) |
| 3567552, 3567554 | s5_mt5_base SEED=7/13 | COMPLETED (valid) |
