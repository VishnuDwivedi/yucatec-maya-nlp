# Next steps: plan and rationale (post mid-progress report)

This file records *what* comes next and *why*, in the order it is being
done. The ordering principle: first do the cheap experiments that make the
core claim harder to dismiss, then the GPU runs that test whether the
tokenization gap actually matters for MT quality, then the work that depends on
other people.

The core claim under test: **standard multilingual subword tokenizers
over-fragment Yucatec Maya, and that over-fragmentation is a measurable cost
for downstream NLP on the language.** Phase 1–2 established the first half
with two tokenizers. Each step below either strengthens that half or tests the
second half.

---

## Step 1 — Tokenizer comparison: add XLM-R and NLLB-200 ✅ done

**What.** `scripts/tokenization_benchmark.py` now also measures
`xlm-roberta-base` (XLM-R) and `facebook/nllb-200-distilled-600M` (NLLB-200)
on the same 500-sentence samples. The mBERT and mT5 numbers reproduce the
committed mid-progress run exactly. Figure:
`results/figures/tokens_per_word_all_tokenizers.png`.

**Why this first.**
- *Robustness of the main finding.* With only mBERT and mT5, a reviewer can
  say the gap is an artifact of two older vocabularies. If the gap holds under
  a 250k-piece CC-100 vocabulary (XLM-R) and an MT-specific vocabulary
  (NLLB-200), it's a property of the approach, not of one model.
- *NLLB is the strongest test.* NLLB-200 was built to cover low-resource
  languages and includes three Indigenous languages of the Americas (Aymara
  `ayr_Latn`, Guarani `grn_Latn`, Quechua `quy_Latn`). **Yucatec Maya
  (`yua_Latn`) is not among its language codes** (checked against the
  tokenizer's special tokens). If even this vocabulary over-fragments Maya, it
  supports the "semantic sovereignty" argument: broad coverage efforts still
  leave this language out.
- *Cost.* CPU-only, minutes, no new data. Highest evidence-per-hour of any
  remaining item.

**Result (tokens/word, 500 sentences per language):**

| Tokenizer | Maya CPLM | Maya CCC | English | Hindi | Maya/Eng (CPLM–CCC) | Maya/Hindi (CPLM–CCC) |
|-----------|-----------|----------|---------|-------|---------------------|-----------------------|
| mBERT     | 3.09 | 2.86 | 1.32 | 2.01 | 2.33x–2.16x | 1.54x–1.42x |
| mT5       | 3.19 | 2.91 | 1.56 | 2.08 | 2.05x–1.87x | 1.53x–1.40x |
| XLM-R     | 2.98 | 2.72 | 1.41 | 1.50 | 2.11x–1.92x | 1.99x–1.81x |
| NLLB-200  | 2.77 | 2.51 | 1.41 | 1.47 | 1.96x–1.78x | 1.89x–1.71x |

**What this shows.**
- The Maya penalty holds under all four tokenizers: **1.8–2.3x English**.
  NLLB-200 is the least bad, but still ~2x on the legal-register corpus.
- The *Hindi* comparison depends on the tokenizer. XLM-R and NLLB handle Hindi
  almost as well as English (~1.5 tokens/word), so against those tokenizers
  Maya is ~1.7–2.0x Hindi, not ~1.5x. The final report should give a range,
  not the single "~1.5x" figure from the mid-progress report.
- Correction to carry into the final report: the earlier "~2.0–2.3x English"
  summary is right for CPLM. On the everyday-register corpus (YUA-ES-CCC) the
  range is 1.78–2.16x.
- The orthography normalizer barely changes fertility (<1% under every
  tokenizer; e.g. NLLB CPLM 2.769 → 2.749). The normalizer is useful for
  *consistency*, but it can't close the gap. The fragmentation comes from the
  vocabulary, not from spelling variation. That's a useful negative result in
  its own right.

---

## Step 2 — Spanish→English control experiment (prepared; awaiting `sol` runs)

**What.** Fine-tune mT5-small on a Spanish→English parallel set with the
*same* recipe as Baseline 2: 10,822 train / 1,352 dev / 1,354 test pairs,
3 epochs, batch 16, lr 3e-4, bf16, same max lengths, same A100. Only the
language pair changes.

**Why.** BLEU 4.28 / ChrF 21.87 on its own can't be attributed to anything.
It could come from tokenization, the small corpus, the legal/biblical domain,
or mT5-small's capacity. The control holds corpus size, recipe and model fixed
and swaps in a source language that mT5 tokenizes efficiently
(Spanish ≈ 1.5–1.8 tokens/word vs Maya ≈ 3.2 under mT5). If the same
setup reaches a much higher score on Spanish→English, the low Maya scores
are due to the language/representation side, not to the training setup.

**Design choices and their reasons.**
- *Match size exactly (10,822 pairs)*, so data quantity is not a confound.
- *Match domain as closely as possible.* CPLM mixes legal/administrative text
  with Bible verses. The control should draw from comparable registers
  (e.g. legal/governmental and Bible es–en text from OPUS), subsampled to the
  same size. A news corpus would make the control easier for reasons unrelated
  to tokenization.
- *Report ChrF as the primary metric.* Character-level ChrF is less
  sensitive than BLEU to the morphological richness of the *target*, so it's
  the fairer cross-pair comparison. Report BLEU alongside it.

**Known limitation, stated upfront.** Spanish→English differs from
Maya→Spanish in more than tokenizer fertility: mT5 saw vastly more Spanish
and English in pretraining. So the control separates "a language mT5 knows
and tokenizes well" from "a language it doesn't". It can't separate fertility
from pretraining exposure. To get closer to fertility alone, add:
- **Within-Maya fertility analysis (cheap add-on).** `finetune_mt5.py`
  currently saves only aggregate metrics. Make it also write per-sentence test
  predictions. Then bin the Maya test sentences by tokens/word and plot
  sentence-level ChrF per bin. If ChrF falls as fertility rises *within the
  same language and model*, that ties fertility to quality without the
  cross-language confound. This needs no extra training run, only the saved
  predictions from the next run.

**Cost.** One `sol` job (~same wall-clock as job 1639176).

**Status (prepared, not yet run).**
- Control corpus built: `data/raw/es_en_control/` (`scripts/prepare_es_en_control.py`).
  Building it showed CPLM is **not purely legal text**: ~59% of pairs are New
  Testament verses (verse numbers kept on both sides, which a model can copy),
  ~41% Mexican legal text. The control mirrors this per split: 6,394 / 778 / 802
  Bible pairs from OPUS bible-uedin (NT), the rest from JRC-Acquis, length-matched
  (mean Spanish length 26.3 vs CPLM 26.6 words; 61 of 13,528 pairs needed a
  neighbouring length bin). The legal half is EU law, not the Mexican
  constitution, so domains are register-matched rather than content-matched.
- `finetune_mt5.py` is now configurable (data dir, language pair, max lengths)
  and writes per-sentence test predictions. Defaults are unchanged.
- `scripts/submit_mt5_experiment.sbatch` runs three jobs, one per experiment:
  `es_en_control`, `maya_es_rerun` (Baseline 2 again, saving predictions and
  checking it reproduces) and `maya_es_src256` (below).

**A related finding while preparing this: truncation.** Baseline 2 truncates
sources at 128 mT5 tokens. On the CPLM test set that cuts off **22.0% of Maya
sources (298/1,354) but only 5.2% of the same sentences in Spanish (71/1,354)**.
For roughly one Maya sentence in five, the model never sees the end of the
sentence but is still scored against the full reference. That's a concrete way
over-fragmentation lowers MT quality under a fixed context budget.
`maya_es_src256` reruns Baseline 2 with a 256-token source limit and nothing
else changed. The gain it gives is the share of the gap that comes from
truncation alone. Whatever gap remains after it is the part the control and
the within-Maya analysis have to explain.

---

## Step 3 — Combined CPLM + YUA-ES-CCC retrain (GPU)

**What.** Retrain Baseline 2 on CPLM train + YUA-ES-CCC (with a held-out CCC
test split). Evaluate on each test set separately as well as combined.

**Why.**
- *More data is the obvious fix for a low-resource baseline.* This
  measures how much of the gap more data closes, which frames how much is
  left for tokenization-side fixes to explain.
- *Register coverage.* CPLM is legal/biblical. YUA-ES-CCC is everyday
  communicative language. A model trained on one register says little about
  the language as speakers use it, which matters for the community-facing
  goals in Phase 5.
- *Report per-domain scores, not only the pooled score*, so a gain on the
  larger domain can't hide a loss on the smaller one.

**Ordered after Step 2** because the control explains Baseline 2's number.
Without it, a better combined score is just "a bigger number", with nothing to
compare it to.

---

## Step 4 — Provenance housekeeping

**What.** Pull the remaining Slurm `.out` log off `sol` into `results/logs/`
so all five Baseline 2 submissions are committed.

**Why.** The report cites five submissions and three fixed bugs. The raw
logs are the evidence for that account, so the record should be complete
before the final report cites it. It's trivial now and harder later, since
cluster scratch space gets purged.

---

## Step 5 — Human glyph/semantic annotation (Phase 3) — start the outreach now

**Why now, even though the work comes later.** It depends on a linguist's
availability, not on our compute. The ResNet18 result (macro-F1 0.266 vs
0.114, accuracy 0.640 vs a majority baseline of 0.668) is a mixed finding. The
catalog's `word_class` labels are coarse, and 66.8% of signs are nouns.
Expert annotation is what would move this past a proof of concept, and that
lead time is the bottleneck.

---

## Step 6 — Interface prototype and community feedback (Phase 5)

**Why last.** A prototype should show the improved pipeline from Steps 1–3,
not the baseline. Feedback from Maya speakers is the point of the "semantic
sovereignty" framing, so outreach (like Step 5) should start early even
though the build comes last.
