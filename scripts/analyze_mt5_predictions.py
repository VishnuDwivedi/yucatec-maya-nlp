"""
Sentence-level analysis of the Baseline 2 follow-up runs (docs/NEXT_STEPS.md, Step 2).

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
from pathlib import Path

import numpy as np
import sacrebleu
from transformers import AutoTokenizer

RUNS = {
    "maya_es_rerun": "results/mt5_maya_es_rerun_test_predictions.tsv",
    "maya_es_src256": "results/mt5_maya_es_src256_test_predictions.tsv",
    "es_en_control": "results/mt5_es_en_control_test_predictions.tsv",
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

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
