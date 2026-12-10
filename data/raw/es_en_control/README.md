# Spanish–English control corpus (Baseline 2 control)

Built by `scripts/prepare_es_en_control.py` (seed 576) to match the CPLM
Maya–Spanish splits in size (10,822 / 1,352 / 1,354), domain mix (CPLM pairs
starting with a verse number on both sides are counted as Bible: 6,394 / 778 / 802),
and Spanish sentence-length distribution. `manifest.json` records the exact counts.
Rationale: `docs/EXPERIMENT_LOG.md`, Step 2.

Sources (via OPUS, https://opus.nlpl.eu):
- **bible-uedin v1** (New Testament only), CC0 1.0. Cite: Christodouloupoulos &
  Steedman (2015), "A massively parallel corpus: the Bible in 100 languages",
  *Language Resources and Evaluation* 49(2).
- **JRC-Acquis v3.0** (EU legislation), distributed under the original source's
  terms (European Commission, reuse with acknowledgement). Cite: Steinberger et al.
  (2006), "The JRC-Acquis: A multilingual aligned parallel corpus with 20+
  languages", LREC; and Tiedemann (2012), "Parallel Data, Tools and Interfaces
  in OPUS", LREC.

Known differences from CPLM that the matching cannot remove: the legal half is EU
legislation rather than the Mexican constitution, and the Spanish Bible translation
differs from the one in CPLM. These are register-matched, not content-matched.
