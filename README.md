# Semantic Sovereignty in NLP: Yucatec Maya Tokenization

CSE 576 project measuring the "tokenization tax" that standard multilingual
subword tokenizers (mBERT, mT5, XLM-R, NLLB-200) impose on Yucatec Maya, an agglutinative,
tonal, low-resource Indigenous language, relative to Spanish, Hindi, and
English.

**Author:** Vishnu Dwivedi (vdwived2@asu.edu)

© 2026 Vishnu Dwivedi<br>
Developed as a course project for CSE 576: Topics in NLP, Fall 2026, at Arizona State University.<br>
Course instructor: Dr. Vivek Gupta.

**Final report:** [`report_tex/final.pdf`](report_tex/final.pdf) (LaTeX source `report_tex/final.tex`).

**Main results** (Maya→Spanish, ChrF, mean ± s.d. over 3 seeds, all trained on CPLM + YUA-ES-CCC):
NLLB-200-600M **46.7 ± 0.1** (CPLM) / **40.7 ± 0.3** (CCC held-out topics);
mT5-small 22.7 ± 0.9 / 27.2 ± 1.4; mT5-small + continued Maya pretraining 24.9 ± 0.4 / 29.4 ± 0.2;
mT5-base 33.5 ± 2.1 / 37.4 ± 0.5. Allowing subword pieces to span the glottal stop cuts
Maya fertility from 3.21 to 1.39 tokens/word but lowers ChrF unless the new tokens are pretrained.

## Quick demo (CPU, ~15 s)

```bash
python3 scripts/demo.py                          # default CCC test sentence
python3 scripts/demo.py --index 200 --test cplm  # any test row
```
Shows a Maya sentence's tokenization (original mT5 vs Maya pieces vs glottal-aware pieces)
and the reference next to each trained model's translation (from the committed predictions).

## Dependencies

- Python 3.10+.
- Tokenization benchmark and figures (CPU is fine): `transformers`, `sentencepiece`,
  `protobuf`, `tiktoken`, `matplotlib`, `numpy`.
- Translation experiments (GPU, tested on 1× A100 80 GB): exact versions used for every
  reported run are pinned in `scripts/setup_sol_env.sh`:
  `torch==2.15.0 transformers==4.53.2 datasets==4.8.4 evaluate==0.4.6 sacrebleu sentencepiece accelerate protobuf tiktoken`.
  Each run's log in `results/logs/` also prints the versions and GPU it ran on.
- Glyph classification: `torch`, `torchvision`, `scikit-learn`, `Pillow`, `requests`.

## Obtaining the data

All processed text data used in the paper is committed under `data/raw/` (see
**Datasets** below for sources). The derived splits can be rebuilt from the raw
corpora with `scripts/prepare_ccc_split.py` (YUA-ES-CCC context-held-out split and the
CPLM+CCC combined set) and `scripts/prepare_es_en_control.py` (Spanish→English control;
downloads OPUS bible-uedin and JRC-Acquis). The 141 MB epigraphic database is committed
gzipped (`gunzip data/raw/maya_corpus_epigraphic/maya_corpus.db.gz`). Pretrained models
are downloaded from the Hugging Face Hub on first use.

## Reproducing the main results

```bash
python3 scripts/tokenization_benchmark.py          # Table 1 -> results/tokenization_benchmark.json
python3 scripts/make_figures.py                     # fertility figures
# On a Slurm GPU cluster (one-time venv, then one job per experiment):
bash scripts/setup_sol_env.sh
for e in s3_combined s4_cpt s4_tokext s4_tokext_std s4_tokext_cpt s4_nllb s5_mt5_base es_en_control; do
  sbatch --job-name=mt5-$e --export=ALL,EXP=$e scripts/submit_mt5_experiment.sbatch
done
# extra seeds: add SEED=7 or SEED=13 to --export
python3 scripts/analyze_mt5_predictions.py          # -> results/mt5_prediction_analysis.json (Tables 2-4)
python3 scripts/make_final_figures.py               # -> report_tex/fig_chrf_by_model.pdf (Figure 1)
```
Every experiment name, what it changes and why is documented at the top of
`scripts/submit_mt5_experiment.sbatch` and in `docs/EXPERIMENT_LOG.md`. Per-sentence
predictions and metrics for every reported run are already in `results/`, so the
tables can be regenerated without a GPU by running only the analysis script.

## What's here

```
cse576/
├── Mid_Progress_Report.docx       # mid-progress report (Word)
├── report_tex/                    # mid-progress report (ACL LaTeX + compiled PDF)
│   ├── main.tex
│   ├── main.pdf
│   ├── custom.bib, acl.sty, acl_natbib.bst
│   └── tokens_per_word.png
├── PROGRESS_REPORT.md / .docx     # earlier progress snapshot
├── data/raw/
│   ├── cplm_maya_spanish/         # Maya <-> Spanish parallel text (train/dev/test)
│   ├── yua_es_ccc/                # YUA-ES-CCC Maya <-> Spanish phrase pairs
│   ├── americasnlp2024_st2/       # AmericasNLP 2024 Shared Task 2 (Maya)
│   ├── es_en_control/             # Spanish-English control, matched to CPLM (OPUS)
│   ├── yua_es_ccc_split/          # YUA-ES-CCC split by held-out communicative context
│   ├── combined_cplm_ccc/         # CPLM + CCC train/dev for Step 3
│   ├── flores200/                 # FLORES-200 devtest: English, Hindi, Spanish
│   ├── maya_sign_catalog/         # Classic Maya glyph sign catalog
│   └── maya_corpus_epigraphic/    # Classic Maya hieroglyphic epigraphic DB (gzipped)
├── scripts/
│   ├── download_flores.py         # pulls FLORES-200 devtest sets from Meta's release
│   ├── tokenization_benchmark.py  # computes tokens/word under mBERT, mT5, XLM-R, NLLB-200
│   ├── make_figures.py            # generates the bar chart + sample fragmentation table
│   ├── orthography_normalizer.py  # glottal-stop / colonial-spelling / NFC normalization
│   ├── finetune_mt5.py            # Baseline 2: mT5-small fine-tuning (any pair; default Maya->Spanish)
│   ├── submit_mt5_baseline.sbatch # Slurm batch script for ASU RC `sol` (Baseline 2, job 1639176)
│   ├── prepare_es_en_control.py   # builds the Spanish->English control corpus
│   ├── prepare_ccc_split.py       # context-held-out CCC split + combined CPLM+CCC set
│   ├── analyze_mt5_predictions.py # sentence-level analysis of all mT5 runs
│   ├── setup_sol_env.sh           # one-time venv on sol for the mT5 jobs
│   ├── extend_mt5_vocab.py        # add Maya subword pieces to mT5's vocabulary (+ glottal-aware option)
│   ├── pretrain_mt5_maya.py       # continued span-corruption pretraining on Maya text
│   ├── submit_mt5_experiment.sbatch # Slurm: es->en control, Maya rerun, Maya src-len-256 ablation
│   ├── prepare_glyph_classification.py # Phase 3 start: build glyph word_class dataset
│   └── train_glyph_classifier.py  # Phase 3 start: ResNet18 transfer learning + 5-fold CV
└── results/
    ├── tokenization_benchmark.json
    ├── sample_tokenizations.json
    ├── mt5_maya_es_test_metrics.json  # real Baseline 2 test-set BLEU/ChrF
    ├── glyph_classification_cv_metrics.json  # Phase 3 start: glyph classifier CV results
    ├── logs/                          # raw Slurm .out logs (provenance trail)
    └── figures/tokens_per_word.png
```

## Datasets

- **CPLM Maya–Spanish corpus** (`data/raw/cplm_maya_spanish/`): 10,822 train /
  1,352 dev / 1,354 test sentence pairs, sourced from the
  `RIKEN-DKO/iikim_translator` GitHub release of the CPLM corpus. Not purely
  legal text: ~59% of pairs are New Testament verses (verse number kept at the
  start of both sides), ~41% Mexican legal text (constitution etc.).
- **Spanish–English control** (`data/raw/es_en_control/`): 10,822 / 1,352 /
  1,354 pairs from OPUS bible-uedin (NT) + JRC-Acquis, matched to CPLM per
  split in size, Bible/legal mix and Spanish sentence length. Built by
  `scripts/prepare_es_en_control.py`; sources, licenses and caveats in
  `data/raw/es_en_control/README.md`.
- **YUA-ES-CCC** (`data/raw/yua_es_ccc/`): 14,332 Maya–Spanish phrase pairs,
  everyday register, 31 communicative contexts (market, school, family,
  weather, etc.). CC-BY-4.0, from `github.com/alemol/yua-es-ccc`
  (CentroGeo + SEDECULTA). This is the corpus the original proposal's
  "14,438 sentences" figure referred to; a subset of it was used in the
  AmericasNLP 2024 Shared Task 2.
- **AmericasNLP 2024 Shared Task 2 — Maya** (`data/raw/americasnlp2024_st2/`):
  595 train / 150 dev / 311 test rows. This is a *morphosyntactic
  transformation* task (negation, tense, person, etc. changes on a base
  sentence), not a parallel translation corpus — useful for tokenization
  benchmarking and morphological evaluation, not for MT fine-tuning.
- **Maya hieroglyph sign catalog + epigraphic database**
  (`data/raw/maya_sign_catalog/`, `data/raw/maya_corpus_epigraphic/`):
  2,449 glyph signs (Thompson/Montgomery numbers, logographic readings,
  image URLs) and a 141MB SQLite database of Classic Maya hieroglyphic
  inscriptions (sites, museum objects, glyph blocks) from mayacorpus.org.
  **This is Classic Maya hieroglyphic script data, not modern Yucatec Maya
  text** — it's the right source for Phase 3 (SEETOK-Maya / glyph
  annotation), not for the Phase 1–2 tokenization-tax measurement, which
  uses the alphabetic corpora above. Keep these two kinds of "Maya data"
  separate in any analysis. The `.db` file itself is gitignored (141MB);
  only the 25MB gzip is committed — decompress with
  `gunzip data/raw/maya_corpus_epigraphic/maya_corpus.db.gz`.
- **FLORES-200 devtest** (`data/raw/flores200/`): 1,012 sentences each for
  English (`eng_Latn`), Hindi (`hin_Deva`), and Spanish (`spa_Latn`), pulled
  directly from Meta's public `flores200_dataset.tar.gz` (not the gated HF
  mirror). Yucatec Maya is **not** included in FLORES-200 — verified by
  enumerating all 200+ language files in the release. (A `yua_Latn` file
  under this name elsewhere is not real FLORES-200 data — see Known Issues.)

## Known issues / things to double check

- `flores200/yua_Latn.dev`  is a  placeholder, not real
  data — Yucatec Maya genuinely is not in FLORES-200. .
- The CPLM corpus used here (13,528 pairs) was obtained via a GitHub mirror,
  not by request to the original LREC-2020 authors.

## How to run

Requires Python 3.10+ and `pip install transformers matplotlib sentencepiece datasets evaluate sacrebleu accelerate`.
The glyph classifier (below) additionally needs `pip install torch torchvision scikit-learn Pillow requests`.

```bash
# 1. (Already done) Re-download FLORES-200 devtest sets if missing:
python scripts/download_flores.py

# 2. Run the tokenization benchmark (mBERT, mT5, XLM-R, NLLB-200 tokens/word by language,
#    including a normalized-orthography variant for Maya):
PYTHONPATH=scripts python scripts/tokenization_benchmark.py
# -> writes results/tokenization_benchmark.json

# 3. Generate the bar chart and sample fragmentation examples:
python scripts/make_figures.py
# -> writes results/figures/tokens_per_word.png (mBERT/mT5, as in the mid-progress report),
#    results/figures/tokens_per_word_all_tokenizers.png (all four), and
#    results/sample_tokenizations.json

# 4. Try the orthography normalizer directly:
python scripts/orthography_normalizer.py
```

Steps 1–4 need no GPU — they only call each tokenizer's `.tokenize()` method
or do plain string rewriting, no model forward pass or training.

### Baseline 2: mT5 fine-tuning on ASU Research Computing (GPU required)

`scripts/finetune_mt5.py` fine-tunes mT5-small on CPLM for Maya→Spanish
translation and reports BLEU/ChrF on the held-out test split.
`scripts/submit_mt5_baseline.sbatch` is a ready-to-submit Slurm job for the
ASU RC `sol` cluster (1 GPU, `general` partition, `class` QOS, account
`class_cse57669240fall2026`, ~3hr walltime). Dependencies are pinned in the
sbatch script itself (`transformers==4.53.2`, `datasets==4.8.4`,
`evaluate==0.4.6`) to avoid API drift from an unpinned `pip install`. From
this directory on `sol`:

```bash
sbatch scripts/submit_mt5_baseline.sbatch
```

Check status with `squeue -u $USER`; results land in
`results/mt5_maya_es_test_metrics.json`.

**Follow-up experiments** (control + ablations, same recipe; rationale in
`docs/EXPERIMENT_LOG.md`, Step 2) use `scripts/submit_mt5_experiment.sbatch`, one job
per experiment. Each writes `results/mt5_<EXP>_test_metrics.json` and a
per-sentence `results/mt5_<EXP>_test_predictions.tsv` (source, reference,
hypothesis, source token count, truncation flag, sentence ChrF):

```bash
# (once, locally or on sol) build the Spanish->English control corpus — already committed
python scripts/prepare_es_en_control.py

sbatch --job-name=mt5-es-en-control  --export=ALL,EXP=es_en_control  scripts/submit_mt5_experiment.sbatch
sbatch --job-name=mt5-maya-es-rerun  --export=ALL,EXP=maya_es_rerun  scripts/submit_mt5_experiment.sbatch
sbatch --job-name=mt5-maya-es-src256 --export=ALL,EXP=maya_es_src256 scripts/submit_mt5_experiment.sbatch
```

**This has been run end-to-end on `sol` and produced real results:**
test loss 2.35, **BLEU 4.28**, **ChrF 21.87** (mT5-small, 3 epochs, batch
size 16, single A100, bf16; see `results/mt5_maya_es_test_metrics.json` for
the full output and `report_tex/main.tex` / `report_tex/main.pdf` for
analysis). Getting a valid run required fixing three real issues along the
way: the `transformers` `Trainer` API renaming `tokenizer=` to
`processing_class=`; `fp16` training producing `NaN` loss on T5-family
models (fixed by switching to `bf16`); and an unpinned `pip install`
grabbing a newer `transformers` release that had dropped the
`warmup_ratio` argument (fixed by pinning exact versions). All three fixes
are already applied in `scripts/finetune_mt5.py` and
`scripts/submit_mt5_baseline.sbatch` above. The raw Slurm `.out` logs for
each of the 5 submitted jobs (including the 3 failed attempts) are kept
under `results/logs/` as the provenance trail behind the reported numbers;
see `results/logs/README.md` for which job ID is which.

### Glyph word-class classification (Phase 3 start)

The glyph sign catalog (`data/raw/maya_sign_catalog/maya_sign_catalog.csv`)
already carries real linguistic annotation per sign: a `word_class` field
(noun, transitive verb, numeral, etc.) alongside each sign's image. This is
usable right now as a small labeled image-classification dataset, ahead of
recruiting a human annotator for the rest of Phase 3.

```bash
# 1. Filter the catalog to a clean single-label subset, download glyph
#    images, and write a training manifest:
python scripts/prepare_glyph_classification.py
# -> downloads data/raw/maya_sign_catalog/images/*.png
# -> writes data/raw/maya_sign_catalog/glyph_classification_manifest.csv

# 2. Fine-tune an ImageNet-pretrained ResNet18 on the manifest, evaluated
#    with stratified 5-fold cross-validation against a majority-class
#    baseline (needs torch, torchvision, scikit-learn, Pillow, requests):
python scripts/train_glyph_classifier.py
# -> writes results/glyph_classification_cv_metrics.json
```

Of the 2,449 cataloged signs, 1,213 have no `word_class` label and are
excluded; of the labeled rows, compound/uncertain labels (e.g. `"noun;
transitive verb"`, `"transitive verb?"`) are also excluded for being
ambiguous. The task is further scoped to the 7 classes with >=14 examples
(**noun, transitive verb, intransitive verb, numeral, adjective, numeral
classifier, positional root** — 1,079 rows), since classes with fewer
examples can't support stratified 5-fold CV; this is a scoping decision, not
a silent drop.

**Real result (5-fold stratified CV, ResNet18 transfer learning vs.
majority-class baseline):**

| | Accuracy | Macro-F1 |
|---|---|---|
| Model | 0.640 ± 0.019 | **0.266 ± 0.030** |
| Majority-class baseline | **0.668 ± 0.002** | 0.114 ± 0.000 |

This is a genuinely mixed, reportable result rather than a clean win: the
model's raw accuracy is slightly *below* the majority-class baseline
(noun is 66.8% of the data, so always guessing "noun" scores well on
accuracy alone), but its macro-F1 is more than 2x the baseline's, because it
actually recovers some signal on minority classes (numeral recall 0.39,
intransitive verb recall 0.17, transitive verb recall 0.20) that a
majority-class guess gets zero credit for by construction. `positional root`
(14 examples total, ~3/fold) was never correctly predicted — too few
examples per fold to learn. This is the expected shape of transfer learning
on a small, long-tailed dataset, and is reported as-is rather than tuned
until accuracy alone looks better.

## License and third-party notices

This repository's own code, documentation, figures and result files are released under
the **MIT License** (see [`LICENSE`](LICENSE)). The MIT license does **not** cover
third-party data or models, which keep their own terms:

| Resource | Use here | License / terms |
|---|---|---|
| CPLM Maya–Spanish corpus (created by Sierra Martínez et al., LREC 2020; split released by Rangel & Kobayashi, AmericasNLP 2024, via `RIKEN-DKO/iikim_translator`) | MT training/eval | Terms of the original release; redistributed unchanged for research |
| YUA-ES-CCC (Molina-Villegas et al.; CentroGeo + SEDECULTA) | MT training/eval | CC BY 4.0 |
| AmericasNLP 2024 Shared Task 2 (Maya) | tokenization samples | Shared-task data terms |
| FLORES-200 (Meta) | tokenization samples | CC BY-SA 4.0 |
| OPUS bible-uedin (Christodouloupoulos & Steedman, 2015) | es→en control | CC0 1.0 |
| JRC-Acquis (Steinberger et al., 2006) | es→en control | European Commission reuse terms, with acknowledgement |
| Maya sign catalog / epigraphic database (mayacorpus.org) | glyph classification | Terms of mayacorpus.org; research use, attribution retained |
| mT5-small / mT5-base (Google) | models | Apache 2.0 |
| NLLB-200-distilled-600M (Meta) | model | CC BY-NC 4.0 (non-commercial) |
| mBERT (Apache 2.0), XLM-R (MIT) | tokenizers | as listed |

Please cite the original dataset and model papers (listed in `report_tex/custom.bib`)
when using them.

## Status

The final paper is [`report_tex/final.pdf`](report_tex/final.pdf). Earlier milestones:
`report_tex/main.pdf` (ACL-format mid-progress report) and `Mid_Progress_Report.docx`.
Short version of the status as the project progressed:

- **Tokenization-fertility audit:** done, now across four tokenizers
  (mBERT, mT5, XLM-R, NLLB-200) and two Maya corpora (CPLM, legal register;
  YUA-ES-CCC, everyday register). Maya sees **1.8–2.3x** more tokens/word
  than English under every tokenizer. Against Hindi the gap is 1.4–1.5x under
  mBERT/mT5 but 1.7–2.0x under XLM-R/NLLB-200, which tokenize Hindi
  efficiently. NLLB-200 does not include Yucatec Maya among its 200 languages.
- **Orthography normalizer:** implemented (`scripts/orthography_normalizer.py`);
  glottal-stop unification, colonial `c`/`qu`→`k` mapping, Unicode NFC.
- **Baseline 2 (mT5 fine-tuning):** done, real results above. Low BLEU is
  expected for this corpus size and is analyzed, not hidden, in the report.
- **SEETOK-Maya / glyph annotation (Phase 3):** started. The glyph sign
  catalog's existing `word_class` field was used to train a transfer-learning
  classifier (ResNet18, 5-fold CV); results above. Full glyph/semantic
  annotation by a human linguist is still pending.

- **Baseline 2 control (Spanish→English, matched corpus):** done. Same
  recipe: es→en ChrF 48.5 / BLEU 27.3 vs Maya→es ChrF 21.2 / BLEU 4.5. Raising
  the source limit from 128 to 256 tokens (22% of Maya sources truncated at
  128 vs 5% of the same sentences in Spanish) recovers +2.4 ChrF, ~9% of the
  gap. Within Maya, sentence-level fertility does not predict lower quality.
  CPLM's legal test half overlaps heavily with train (66.5% of sources); on
  unseen sentences Maya→es is BLEU 3.44 / ChrF 20.3. Details in
  `docs/EXPERIMENT_LOG.md` (Step 2 results) and `results/mt5_prediction_analysis.json`.

- **Combined CPLM + YUA-ES-CCC retrain (Step 3):** done. YUA-ES-CCC is split by
  held-out communicative context (it's built from conjugation paradigms, so a
  phrase-level split leaks). Doubling the data (22,318 pairs) gives at most
  +0.4–0.5 ChrF on either test set. The registers don't transfer: a CPLM-only
  model gets ChrF 12.5 on everyday phrases, a CCC-only model 7.9 on Bible/legal
  text. Best everyday score on unseen topics: ChrF 25.7 (combined). Details in
  `docs/EXPERIMENT_LOG.md` (Step 3 results).

- **Model-side interventions (Step 3b, runs `s4_*`):** done. **NLLB-200 (600M)**
  fine-tuned on the same data reaches ChrF 46.6 (CPLM) / 40.6 (CCC held-out topics),
  vs 24.5 / 29.2 for the best mT5-small setup and 48.5 for the es→en control.
  Continued pretraining on Maya text gives mT5 +3 ChrF. **Tokenizer finding:** letting
  subword pieces span the glottal-stop apostrophe cuts Maya fertility from 3.2 to 1.4
  tokens/word, but that vocabulary *hurts* translation unless the new tokens are
  pretrained (too little data to learn them). Details in `docs/EXPERIMENT_LOG.md`.

- **Size control + seed replicates (Step 3c):** mT5-base (580M) reaches ChrF 35.1 /
  37.3, recovering about half (CPLM) to three-quarters (CCC) of NLLB's lead over
  mT5-small, so capacity matters a lot. Over 3 seeds: NLLB 46.7 ± 0.1 / 40.7 ± 0.3;
  mT5-small + continued pretraining 24.9 ± 0.4 / 29.4 ± 0.2; mT5-small 22.7 ± 0.9 /
  27.2 ± 1.4. Seed noise for mT5-small is ~±1 ChrF, so the Step 3 data-combination
  and default-vocabulary gains are within noise.

**Next steps and the reasoning behind their order:** see
[`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).
