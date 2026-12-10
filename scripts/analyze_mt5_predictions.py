"""
Sentence-level analysis of the Baseline 2 follow-up runs (docs/EXPERIMENT_LOG.md, Step 2).

Reads the per-sentence prediction files written by finetune_mt5.py and answers:
  1. Control: corpus BLEU/ChrF for Maya->Spanish vs the matched Spanish->English run.
  2. Truncation: sentence ChrF for truncated vs non-truncated Maya sources, and how much
     the 256-token-source run recovers on exactly the sentences truncated at 128.
  3. Fertility (within Maya, same model): sentence ChrF by mT5 tokens/word quintile, and the
     Spearman correlation, both over all sentences and over non-truncated ones only (so
     the fertility effect is not just the truncation effect in disguise).

Usage (from repo root):
  python scripts/analyze_mt5_predictions.py
Writes results/mt5_prediction_analysis.json and prints a summary.
"""
import csv
import json
import re
from pathlib import Path

import numpy as np
import sacrebleu
from transformers import AutoTokenizer

RUNS = {
    "maya_es_rerun": "results/mt5_maya_es_rerun_test_predictions.tsv",
    "maya_es_src256": "results/mt5_maya_es_src256_test_predictions.tsv",
    "es_en_control": "results/mt5_es_en_control_test_predictions.tsv",
    "es_en_control_v1": "results/mt5_es_en_control_v1_test_predictions.tsv",
}
# Training sources per run, to split test scores into seen-in-train vs unseen. CPLM's own
# split puts ~66% of legal test sources verbatim in train; scores on the unseen subset are
# the leakage-free comparison. (v1 control corpus is only in git history: commit 18bf106.)
TRAIN_SRC = {
    "maya_es_rerun": "data/raw/cplm_maya_spanish/train.maya",
    "maya_es_src256": "data/raw/cplm_maya_spanish/train.maya",
    "es_en_control": "data/raw/es_en_control/train.spanish",
}
OUT = Path("results/mt5_prediction_analysis.json")


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["src_truncated"] = int(r["src_truncated"])
        r["sent_chrf"] = float(r["sent_chrf"])
    return rows


def corpus_scores(rows):
    hyps = [r["hypothesis"] for r in rows]
    refs = [[r["reference"] for r in rows]]
    return {
        "n": len(rows),
        "bleu": round(sacrebleu.corpus_bleu(hyps, refs).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(hyps, refs).score, 2),
        "mean_sent_chrf": round(float(np.mean([r["sent_chrf"] for r in rows])), 2),
    }


def spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def fertility_analysis(rows, tokenizer):
    fert = np.array([len(tokenizer.tokenize(r["source"])) / max(len(r["source"].split()), 1)
                     for r in rows])
    chrf = np.array([r["sent_chrf"] for r in rows])
    trunc = np.array([r["src_truncated"] for r in rows], dtype=bool)
    edges = np.quantile(fert, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    bins = np.clip(np.searchsorted(edges, fert, side="right") - 1, 0, 4)
    quintiles = [{
        "quintile": q + 1,
        "tokens_per_word_range": [round(float(edges[q]), 2), round(float(edges[q + 1]), 2)],
        "n": int((bins == q).sum()),
        "mean_sent_chrf": round(float(chrf[bins == q].mean()), 2),
        "truncated_frac": round(float(trunc[bins == q].mean()), 3),
    } for q in range(5)]
    return {
        "quintiles": quintiles,
        "spearman_all": round(spearman(fert, chrf), 3),
        "spearman_non_truncated": round(spearman(fert[~trunc], chrf[~trunc]), 3),
        "n_non_truncated": int((~trunc).sum()),
    }


def main():
    runs = {name: load(p) for name, p in RUNS.items() if Path(p).exists()}
    missing = [n for n in RUNS if n not in runs]
    if missing:
        print("Missing prediction files (skipped):", missing)
    out = {"corpus": {n: corpus_scores(r) for n, r in runs.items()}}

    # Bible vs legal (verse number at the start of both source and reference), and
    # seen-in-train vs unseen sources.
    out["by_domain"], out["by_train_overlap"] = {}, {}
    for n, rows in runs.items():
        bible = [r for r in rows if re.match(r"^\d", r["source"]) and re.match(r"^\d", r["reference"])]
        legal = [r for r in rows if r not in bible]
        out["by_domain"][n] = {"bible": corpus_scores(bible), "legal": corpus_scores(legal)}
        if n in TRAIN_SRC:
            with open(TRAIN_SRC[n], encoding="utf-8") as f:
                train = {l.strip() for l in f}
            seen = [r for r in rows if r["source"] in train]
            unseen = [r for r in rows if r["source"] not in train]
            out["by_train_overlap"][n] = {
                "seen": corpus_scores(seen) if seen else {"n": 0},
                "unseen": corpus_scores(unseen),
            }

    if "maya_es_rerun" in runs:
        rows = runs["maya_es_rerun"]
        t = [r["sent_chrf"] for r in rows if r["src_truncated"]]
        nt = [r["sent_chrf"] for r in rows if not r["src_truncated"]]
        out["truncation_maya_128"] = {
            "n_truncated": len(t), "mean_sent_chrf_truncated": round(float(np.mean(t)), 2),
            "n_not_truncated": len(nt), "mean_sent_chrf_not_truncated": round(float(np.mean(nt)), 2),
        }
        tok = AutoTokenizer.from_pretrained("google/mt5-small")
        out["fertility_maya"] = fertility_analysis(rows, tok)

        if "maya_es_src256" in runs:
            b = {r["idx"]: r for r in runs["maya_es_src256"]}
            subset = [(r["sent_chrf"], b[r["idx"]]["sent_chrf"]) for r in rows if r["src_truncated"]]
            rest = [(r["sent_chrf"], b[r["idx"]]["sent_chrf"]) for r in rows if not r["src_truncated"]]
            out["src256_vs_128"] = {
                "on_sentences_truncated_at_128": {
                    "n": len(subset),
                    "mean_sent_chrf_128": round(float(np.mean([a for a, _ in subset])), 2),
                    "mean_sent_chrf_256": round(float(np.mean([c for _, c in subset])), 2),
                },
                "on_other_sentences": {
                    "n": len(rest),
                    "mean_sent_chrf_128": round(float(np.mean([a for a, _ in rest])), 2),
                    "mean_sent_chrf_256": round(float(np.mean([c for _, c in rest])), 2),
                },
            }

    # Steps 3-4: each model on both test sets (Step 4 models all fine-tune on the combined data
    # and compare against s3_combined); for the CPLM test
    # set also the subset whose source does not occur in CPLM train.
    with open(TRAIN_SRC["maya_es_rerun"], encoding="utf-8") as f:
        cplm_train = {l.strip() for l in f}
    step3 = {}
    for model in ("s3_cplm_only", "s3_ccc_only", "s3_combined",
                  "s4_cpt", "s4_tokext_std", "s4_tokext", "s4_tokext_cpt", "s4_nllb", "s5_mt5_base",
                  "s3_combined_seed7", "s3_combined_seed13", "s4_cpt_seed7", "s4_cpt_seed13",
                  "s4_nllb_seed7", "s4_nllb_seed13", "s5_mt5_base_seed7", "s5_mt5_base_seed13"):
        for test in ("cplm", "ccc"):
            p = Path(f"results/mt5_{model}_{test}_test_predictions.tsv")
            if not p.exists():
                continue
            rows = load(p)
            entry = corpus_scores(rows)
            entry["src_truncated_frac"] = round(sum(r["src_truncated"] for r in rows) / len(rows), 3)
            if test == "cplm":
                entry["unseen_in_cplm_train"] = corpus_scores(
                    [r for r in rows if r["source"] not in cplm_train])
            step3.setdefault(model, {})[test] = entry
    if step3:
        out["step3"] = step3

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
