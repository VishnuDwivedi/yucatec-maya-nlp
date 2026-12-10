# Experiment log (working notes, post mid-progress report)

> **Note.** This is the working log written while the project was in progress: the plan for each
> experiment, why it was run, and results as each Slurm job finished. Early single-seed numbers
> here are superseded by the three-seed results. The final paper
> ([`report_tex/final.pdf`](../report_tex/final.pdf)) is the authoritative source for all reported numbers.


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

## Step 2 — Spanish→English control experiment ✅ done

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

**Setup.**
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

### Step 2 results (sol, 1× A100 80GB, identical recipe; 2026-12-09)

All scores on the full 1,354-sentence test sets. "Trainer" numbers are what
`finetune_mt5.py` reports, comparable to job 1639176; they score against references
round-tripped through the tokenizer, truncated to 128 tokens. "Full-ref" numbers
(`scripts/analyze_mt5_predictions.py`) score against the untruncated reference text
and are the ones to use for comparisons between runs.

| Run (job) | BLEU (Trainer) | ChrF (Trainer) | BLEU (full-ref) | ChrF (full-ref) | Src truncated |
|---|---|---|---|---|---|
| Baseline 2, original (1639176) | 4.28 | 21.87 | – | – | 22.0% |
| Maya→es rerun (3490512) | 4.38 | 21.96 | 4.46 | 21.20 | 22.0% |
| Maya→es, src ≤256 tokens (3490513) | 5.16 | 24.24 | 5.25 | 23.58 | 6.1% |
| **es→en control v2 (3491642)** | **27.67** | **48.93** | **27.33** | **48.47** | 4.2% |
| es→en control v1 (3490511), invalid* | 26.20 | 47.47 | 25.97 | 47.09 | 4.7% |

\* v1 of the control corpus kept both English Bibles in OPUS bible-uedin, so ~40% of
Bible test sources also occurred in train with a different English reference. It's
kept for provenance only. Removing the overlap (v2) *raised* the score slightly,
probably because v2's targets use one consistent English translation.

**1. The control gap is large and holds without leakage.** Same data size, domain
mix, sentence lengths, model and recipe: Spanish→English reaches ChrF 48.5 against
21.2 for Maya→Spanish, a **~27-point ChrF gap** (BLEU 27.3 vs 4.5). This holds in
both registers (Bible 45.2 vs 19.6; legal 51.5 vs 22.5).

**2. CPLM's own split leaks on the legal half.** 66.5% of CPLM's legal test
sources (367/552) occur verbatim in CPLM train, and 80.6% of their references do;
Bible overlap is 2.4%. Maya sentences seen in training score ChrF 22.8, against 20.3
for unseen ones. **On unseen sentences only (968), Maya→Spanish scores BLEU
3.44 / ChrF 20.3**, against 48.5 for the control (which has zero overlap). Report the
unseen-subset number next to the headline Baseline 2 score. Future runs should use
a deduplicated CPLM split.

**3. Truncation explains a measurable but small share.** Raising the source limit to
256 tokens cuts Maya truncation from 22% to 6% and gains +2.4 ChrF overall
(+1.8 on unseen sentences). On exactly the 298 sentences truncated at 128, sentence
ChrF goes from 21.2 to 24.9 (other sentences: 25.8 → 26.0). That's about **9% of the
control gap**. Under a fixed context budget, over-fragmentation does hurt, but it
isn't the main cause of the gap.

**4. Within-Maya fertility doesn't predict lower quality (negative result).** At
the sentence level, tokens/word is *positively* correlated with sentence ChrF
(Spearman +0.17, +0.18 on non-truncated sentences). This is mostly a domain effect:
legal sentences have higher fertility (3.62 vs 2.91 tokens/word) *and* score higher
(they're formulaic, and partly seen in training). Within Bible text the
correlation is −0.02. After controlling for domain and log length, a small positive
partial correlation remains (+0.12). So the within-language analysis gives **no
evidence that sentences fragmented more than other Maya sentences are translated
worse**. Fragmentation looks like a property of the language as a whole under these
vocabularies, not something that varies usefully between sentences.

**What the results support, and what they don't.** The control shows the identical
setup works roughly 2.3x better (ChrF) when the source is Spanish. It can't
separate tokenization from pretraining exposure: mT5 saw vast amounts of Spanish
and almost no Yucatec Maya. The truncation ablation isolates one mechanism that
*is* tokenization-specific, and it accounts for roughly a tenth of the gap. The
within-Maya analysis finds no sentence-level fertility effect. The honest
conclusion for the final report: **Maya is a much harder source language for mT5
under identical conditions. Over-fragmentation has a measurable direct cost
through truncation, but most of the gap is consistent with lack of pretraining
exposure, not with fertility on its own.** Separating those two further needs a
model or tokenizer intervention, e.g. extending mT5's vocabulary with Maya
subwords, or continued pretraining on monolingual Maya, compared at matched
compute.

**Run notes.** Per-job `pip install --force-reinstall` into a shared `~/.local`
broke when jobs ran in parallel (3489711; 3489712 and 3489908 cancelled), and one
compute node couldn't reach PyPI (3489710). Jobs now use a venv built once by
`scripts/setup_sol_env.sh`. All logs are in `results/logs/`.

---

## Step 3 — Combined CPLM + YUA-ES-CCC retrain ✅ done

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

### Step 3 setup

- **CCC split by communicative context, not by phrase** (`scripts/prepare_ccc_split.py`).
  YUA-ES-CCC is built from conjugation paradigms ("Táan in/a/u bin koonol…" =
  "I am / you are / he is going to sell…"), and its sentence frames recur across
  the corpus: ~24% of sampled phrases have a ≥80%-word-overlap near-duplicate
  outside their own paradigm, so a random split leaks. Held out as **test**: milpa,
  weather, work, travel, physical description (1,588 phrases). **Dev**: park, pets,
  local fauna (1,248). **Train**: the other 23 contexts (11,496). Related contexts
  are kept on the same side. After the split, 0/300 sampled test phrases have a ≥0.8
  near-duplicate in train. CCC test therefore measures **generalisation to unseen
  everyday topics**.
- **Combined** = CPLM train + CCC train (22,318 pairs); dev = CPLM dev + CCC dev.
- Three models, same recipe as Baseline 2 (3 epochs, so the combined model gets ~2x
  the steps). Each is tested on **both** test sets (`--test_sets`).

### Step 3 results (sol, 1× A100; jobs 3494672–3494674; 2026-12-09)

Full-reference scores (`results/mt5_prediction_analysis.json` → `step3`):

| Trained on | CPLM test BLEU / ChrF | CPLM test, unseen-in-train ChrF | CCC test BLEU / ChrF |
|---|---|---|---|
| CPLM only (10,822) | 4.41 / 21.28 | 20.42 | 0.13 / 12.52 |
| CCC only (11,496) | 0.02 / 7.89 | 8.72 | 8.81 / 25.66 |
| **CPLM + CCC (22,318)** | **4.91 / 21.65** | **20.94** | **9.97 / 25.67** |

**1. Doubling the data barely helps.** Combined vs single-corpus: +0.4 ChrF
(+0.5 BLEU) on CPLM, +0.5 ChrF on CPLM's unseen sentences, and +0.0 ChrF (+1.2
BLEU) on CCC. For scale, three runs of the identical CPLM-only recipe (1639176,
3490512, 3494672) land within 0.15 ChrF of each other, so the gains are probably
real but small. They're single-seed, though, and much smaller than the ~27-point
gap to the Spanish→English control. **More Maya data of this size and kind does not
close the gap.** Going from ~11k to ~22k pairs is a modest increase; this doesn't
rule out gains at much larger scale, but it doesn't support "more data" as the main
fix at the scale actually available.

**2. No interference.** Mixing registers costs nothing on either test set, so the
combined model is the better single model to carry forward (e.g. for Phase 5).

**3. Registers don't transfer.** The Bible/legal model scores ChrF 12.5 on
everyday phrases, and the everyday model scores 7.9 on Bible/legal text. Each is far
below its in-register score. For this model, formal/religious Maya and
conversational Maya behave almost like different tasks. A system trained only on
CPLM, the larger and more cited corpus, would be close to useless for everyday
language, which is the use case that matters for the community-facing goals.

**4. Everyday Maya on unseen topics is the "easiest" setting, and still far behind.**
ChrF 25.7 on held-out CCC topics, against 48.5 for the Spanish→English control. CCC
phrases are short (mean 4.7 words on test), so no sources are truncated;
the gap here isn't a truncation artifact.

**Implication for what to try next.** Steps 2–3 together point away from data
volume and truncation as the main levers, and toward the model's lack of exposure
to Maya. Candidate next experiments, cheapest first: (a) continued
pretraining of mT5 on monolingual Maya text (the YUA-ES-CCC and CPLM Maya sides plus
any other monolingual text) before fine-tuning; (b) extending the tokenizer with
Maya subwords learned from the corpus, then the same fine-tuning; (c) a
multilingual MT model with related coverage (e.g. NLLB-200 fine-tuned on the same
data), even though it doesn't include Yucatec Maya.

---

## Step 3b — Model-side interventions (runs `s4_*`) ✅ done

**Why.** Steps 2–3 ruled out data volume and truncation as the main levers. The
remaining candidates are (i) the model's lack of exposure to Maya and (ii) the
tokenizer itself. Five runs, all fine-tuned on the Step 3 combined data (22,318
pairs) with the Baseline 2 recipe and tested on both test sets; compare against
`s3_combined`. sol jobs 3510241, 3510247, 3510250, 3510252, 3510258 (1× A100).

- `s4_cpt`: **continued pretraining** of mT5-small with its own span-corruption
  objective on the Maya side of the training data (10 epochs; `scripts/pretrain_mt5_maya.py`),
  then fine-tune. OPUS holds only ~2.6k lines of other monolingual Yucatec Maya (UI
  strings), so this is in-domain pretraining on text the model also sees in
  fine-tuning. It tests the objective, not additional text.
- `s4_tokext_std` / `s4_tokext`: **mT5 vocabulary extended with Maya subwords**
  learned from the training text only (`scripts/extend_mt5_vocab.py`; new rows
  initialised as the mean of the old pieces they replace). `_std` uses default
  SentencePiece settings; `s4_tokext` lets pieces span the **glottal stop**.
- `s4_tokext_cpt`: glottal-aware vocabulary + continued pretraining + fine-tune.
- `s4_nllb`: **NLLB-200-distilled-600M** fine-tuned instead of mT5 (lr 1e-4; Yucatec
  Maya has no NLLB language code, so `quy_Latn` is a placeholder source tag).

**Tokenizer finding (no training needed).** Maya writes the glottal stop with an
apostrophe, as a letter. SentencePiece's default script splitting treats it as
punctuation, so no learned piece can span it, and `ba'atelo'obo'` stays split as
`▁ba ' atelo ' obo '`. Measured on dev text with the tokenizers used on sol
(`results/tokenizer_extension_stats_s4_*.json`):

| mT5 tokenizer | New pieces | Maya CPLM dev tok/word | Maya CCC dev | Spanish CPLM dev |
|---|---|---|---|---|
| original | 0 | 3.21 | 2.90 | 1.75 |
| + Maya pieces (default) | 6,123 | 2.31 (−28%) | 2.29 (−21%) | 1.71 |
| + Maya pieces spanning the glottal stop | 7,027 | **1.39 (−57%)** | **1.72 (−41%)** | 1.71 |

**About half of Maya's over-fragmentation comes from tokenisers treating its
glottal-stop letter as punctuation.** With glottal-aware pieces, Maya needs fewer
tokens per word than English does under the original mT5 tokenizer (1.56), and
Spanish is unaffected.

**Translation results** (full-reference BLEU / ChrF; `results/mt5_prediction_analysis.json` → `step3`):

| Run | CPLM test | CPLM unseen-in-train ChrF | CCC test (held-out topics) | Maya src truncated (CPLM) |
|---|---|---|---|---|
| `s3_combined` (reference) | 4.91 / 21.65 | 20.94 | 9.97 / 25.67 | 22.0% |
| `s4_cpt` | 6.59 / 24.49 | 23.48 | 12.91 / 29.17 | 22.0% |
| `s4_tokext_std` | 5.44 / 23.58 | 22.20 | 10.43 / 25.96 | 12.2% |
| `s4_tokext` (glottal) | 3.20 / 19.90 | 18.65 | 5.25 / 20.54 | 3.8% |
| `s4_tokext_cpt` | 5.64 / 24.62 | 22.84 | 11.33 / 27.17 | 3.8% |
| **`s4_nllb`** | **25.55 / 46.58** | **46.87** | **24.50 / 40.63** | 16.8% |
| *es→en control (Step 2, for scale)* | *27.33 / 48.47* | – | – | 4.2% |

**1. NLLB-200 nearly closes the gap.** Fine-tuned on exactly the same data, NLLB
reaches ChrF 46.6 on CPLM (46.9 on sentences unseen in training) and 40.6 on the
held-out everyday topics. That's +25 and +15 ChrF over the best mT5-small setup, and
within 2 ChrF of the Spanish→English control. Sanity checks: outputs are
genuine translations, not copies (0.4% exact matches on Bible text; exact matches
on legal text are concentrated in the CPLM sentences that also occur in training,
26% vs 11% on unseen ones, and that leakage was equally available to every mT5
run). Held-out-topic vocabulary such as *kool* "milpa" occurs in training (28
lines), and NLLB uses it where every mT5 model outputs *escuela*. **What this
doesn't separate:** NLLB differs from mT5-small in size (600M vs 300M parameters),
in pretraining objective (supervised many-to-many translation, including
Indigenous languages of the Americas, vs denoising), in tokenizer (2.77 vs 3.19
Maya tokens/word), and in possible incidental Maya exposure in its mined training
data. The cheapest disambiguating run is **mT5-base (580M)** with the same recipe:
if it stays near mT5-small, size isn't the explanation.

**2. Exposure helps mT5; it's the largest mT5 gain.** Continued pretraining on the
Maya training text alone gives +2.8 ChrF on CPLM (+2.5 unseen) and +3.5 on CCC.
Repeated identical CPLM-only runs vary by ≤0.15 ChrF, so this is well outside
run-to-run noise (single seed).

**3. Less fragmentation isn't automatically better.** The moderate extension
(`_std`) helps on CPLM (+1.9 ChrF) but barely on CCC (+0.3). Part of its CPLM gain is
likely reduced truncation (22% → 12%; Step 2's 256-token run gained +2.4 the same
way). The glottal-aware extension, which fragments least, is the **worst** run
(−1.8 CPLM, −5.1 CCC). Many frequent Maya words become single new tokens with
averaged initial embeddings that ~22k sentence pairs can't train well. The model
loses subword sharing across related forms and falls back on stock training
phrases (e.g. *"Ellas no siembran plátano en su solar"* for a sentence about
dawn); its outputs are also less varied (965 distinct outputs for 1,588 CCC test
items vs 1,105 for `s3_combined`). Adding continued pretraining (`s4_tokext_cpt`)
recovers most of this (CPLM 24.6, CCC 27.2) but doesn't beat pretraining alone.

**What this means for the project's claim.** Over-fragmentation is real,
measurable, and partly caused by a specific, fixable mismatch (the glottal stop).
But reducing fragmentation alone, without the data to learn the new units, doesn't
improve translation at this scale. The variables that moved quality most were
**exposure to Maya** (+3 ChrF for mT5) and, by far, **starting from a model built for
low-resource translation** (+15 to +25 ChrF). For the final report: present the
glottal-stop finding as a tokenizer-design result, and NLLB as the strongest
system, with the size/objective caveat until the mT5-base control is run.

---

## Step 3c — Size control (mT5-base) and seed replicates ✅ done

### mT5-base: is NLLB's lead just size?

`s5_mt5_base` (job 3530930): mT5-base (580M, about NLLB-600M's size), unchanged mT5
recipe and the same combined data and test sets. Full-reference ChrF, seed 42:

| Model | CPLM | CPLM unseen | CCC (held-out topics) |
|---|---|---|---|
| mT5-small (300M), `s3_combined` | 21.65 | 20.94 | 25.67 |
| **mT5-base (580M)** | **35.10** | **33.87** | **37.28** |
| NLLB-200-distilled-600M | 46.58 | 46.87 | 40.63 |

**Model size matters a lot.** Going from mT5-small to mT5-base, with nothing else
changed, gains +13.5 ChrF on CPLM and +11.6 on CCC. That's ~54% of NLLB's lead over
mT5-small on CPLM and ~77% on CCC. At matched size, NLLB still leads by **+11.5 ChrF on
Bible/legal text** and **+3.3 on everyday phrases**; that remainder is what its MT
pretraining (many-to-many, including Indigenous languages of the Americas), its
tokenizer and any incidental Maya exposure buy. It also means **the Step 2–3b
conclusions were drawn with mT5-small**, the model that was too small for this task.
Effects that looked small there (more data, vocabulary changes) may behave
differently at larger sizes; that's untested.

**Update (3 seeds, jobs 3530930, 3567552, 3567554):** mT5-base ChrF 33.53 ± 2.08 (CPLM),
32.47 ± 1.96 (unseen), 37.35 ± 0.50 (CCC). Capacity explains +10.8 / +10.1 ChrF over
mT5-small's 3-seed mean; NLLB adds a further +13.2 / +3.4. mT5-base is far less
seed-stable than NLLB.

### Seed replicates: which differences are real?

Seeds 7 and 13 added to seed 42 for the three key models (jobs 3560774–3560780; the
first submission, 3532272–3532277, failed because kept checkpoints filled the 100 GB sol
home directory, and jobs now delete their checkpoints after writing results).
Full-reference ChrF, mean ± sample std over 3 seeds:

| Model | CPLM | CPLM unseen | CCC |
|---|---|---|---|
| mT5-small combined | 22.70 ± 0.92 | 22.10 ± 1.01 | 27.23 ± 1.35 |
| mT5-small + continued pretraining | 24.86 ± 0.41 | 23.92 ± 0.57 | 29.38 ± 0.19 |
| NLLB-200 600M | 46.72 ± 0.12 | 47.04 ± 0.16 | 40.74 ± 0.32 |

**Correction to earlier sections.** Steps 3 and 3b cited "≤0.15 ChrF run-to-run
noise"; that came from re-running the *same* seed (jobs 1639176, 3490512, 3494672).
Across *different* seeds, mT5-small varies by ~±1 ChrF, and the seed-42 runs used as the
reference were the lowest of the three. Revised readings:
- **NLLB vs mT5-small (+24 CPLM, +13.5 CCC): robust.** NLLB is also very stable (±0.1–0.3).
- **Continued pretraining (+2.2 CPLM, +2.2 CCC over the 3-seed means): real but
  modest**, about 2 standard deviations of the baseline; it also makes mT5-small much
  more stable across seeds.
- **Combining CPLM + CCC (Step 3, +0.4 ChrF) and the default vocabulary extension
  (Step 3b, +1.9 vs seed 42 but only +0.9 vs the 3-seed mean): within seed noise.**
  Treat both as "no clear effect", single-seed.
- **Glottal-aware vocabulary without pretraining: still clearly worse** (19.9 CPLM /
  20.5 CCC vs 22.7 / 27.2 mean), well outside the noise.
- **Glottal-aware vocabulary + pretraining (24.6 / 27.2) ≈ pretraining alone.**

**Bottom line for the final report.** Over-fragmentation of Maya is real and partly
caused by a fixable design flaw (the glottal stop treated as punctuation: 3.2 → 1.4
tokens/word when fixed). But in these experiments translation quality was driven mainly
by **model capacity** and by **MT-specific multilingual pretraining** (NLLB). Exposure
to Maya text helps modestly. Reducing fragmentation alone doesn't help without the
data to learn the new tokens. Best system: **NLLB-200-distilled-600M fine-tuned on CPLM
+ CCC: ChrF 46.7 ± 0.1 (Bible/legal), 40.7 ± 0.3 (unseen everyday topics).**

**Possible follow-ups** (not run): NLLB with continued pretraining on Maya; the
glottal-aware vocabulary on NLLB or mT5-base; NLLB-1.3B; seeds for the remaining
single-seed runs.

---

## Step 4 — Provenance housekeeping ✅ done (all five Baseline 2 logs now in `results/logs/`)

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
