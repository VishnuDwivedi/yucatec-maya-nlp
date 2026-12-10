"""Final-report figure: ChrF by model on both test sets (mean +- std over seeds where run).

Reads results/mt5_prediction_analysis.json (written by analyze_mt5_predictions.py) and writes
report_tex/fig_chrf_by_model.pdf. Run from the repo root:  python3 scripts/make_final_figures.py
"""
import json
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = json.load(open("results/mt5_prediction_analysis.json"))["step3"]
MODELS = [  # (label, run names: seed 42 first, then replicates if any)
    ("mT5-small: tokenizer\n+ glottal pieces", ["s4_tokext"]),
    ("mT5-small", ["s3_combined", "s3_combined_seed7", "s3_combined_seed13"]),
    ("mT5-small: tokenizer\n+ default pieces", ["s4_tokext_std"]),
    ("mT5-small: glottal\npieces + CPT", ["s4_tokext_cpt"]),
    ("mT5-small + CPT", ["s4_cpt", "s4_cpt_seed7", "s4_cpt_seed13"]),
    ("mT5-base", [r for r in ["s5_mt5_base", "s5_mt5_base_seed7", "s5_mt5_base_seed13"] if r in A]),
    ("NLLB-200 600M", ["s4_nllb", "s4_nllb_seed7", "s4_nllb_seed13"]),
]
SETS = [("cplm", "CPLM test (Bible + legal)", "#257de0"), ("ccc", "CCC test (held-out topics)", "#f47230")]

fig, ax = plt.subplots(figsize=(3.3, 3.4))
h = 0.36
for j, (key, label, color) in enumerate(SETS):
    for i, (_, runs) in enumerate(MODELS):
        vals = [A[r][key]["chrf"] for r in runs]
        m = st.mean(vals)
        sd = st.stdev(vals) if len(vals) > 1 else 0
        y = i + (j - 0.5) * h * 1.08
        ax.barh(y, m, height=h, color=color, label=label if i == 0 else None, zorder=2)
        if sd:
            ax.errorbar(m, y, xerr=sd, color="#333333", capsize=2, lw=0.8, zorder=3)
        ax.text(m + sd + 0.8, y, f"{m:.1f}", va="center", fontsize=6.5, color="#333333")
ax.set_yticks(range(len(MODELS)))
ax.set_yticklabels([m[0] for m in MODELS], fontsize=7)
ax.set_xlabel("ChrF (higher is better)", fontsize=7.5)
ax.tick_params(axis="x", labelsize=7)
ax.set_xlim(0, 55)
ax.grid(axis="x", color="#dddddd", lw=0.5, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=6.5, loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=1, frameon=False)
fig.tight_layout()
fig.savefig("report_tex/fig_chrf_by_model.pdf")
print("wrote report_tex/fig_chrf_by_model.pdf")


# ---------------------------------------------------------------------------
# Figure: fragmentation vs translation quality (the paper's central result).
# x = Maya tokens per word actually fed to each model on the CPLM test set, from the
# src_tokens / src_words columns of its prediction file, minus the fixed per-sentence
# overhead (7 tokens of mT5 task prefix + </s>; 2 NLLB language/EOS tokens). The prefix is
# English, so the extended Maya vocabularies tokenize it the same way.
# y = CPLM test ChrF, mean +- s.d. over seeds where run.
import csv

POINTS = [  # label, runs, family, label offset (points)
    ("mT5-small", ["s3_combined", "s3_combined_seed7", "s3_combined_seed13"], "small", (7, -5)),
    ("+ default vocab", ["s4_tokext_std"], "small", (-4, 9)),
    ("+ glottal-aware vocab", ["s4_tokext"], "small", (7, -2)),
    ("+ glottal vocab + CPT", ["s4_tokext_cpt"], "small", (-6, 9)),
    ("+ CPT", ["s4_cpt", "s4_cpt_seed7", "s4_cpt_seed13"], "small", (7, 4)),
    ("mT5-base", ["s5_mt5_base", "s5_mt5_base_seed7", "s5_mt5_base_seed13"], "base", (7, 0)),
    ("NLLB-200 600M", ["s4_nllb", "s4_nllb_seed7", "s4_nllb_seed13"], "nllb", (7, -1)),
]
FAMILY = {"small": ("mT5-small (300M) variants", "#257de0"),
          "base": ("mT5-base (580M)", "#f47230"),
          "nllb": ("NLLB-200 (600M, MT-pretrained)", "#00b894")}
OVERHEAD = {"small": 7, "base": 7, "nllb": 2}


def fertility(run, overhead):
    rows = list(csv.DictReader(open(f"results/mt5_{run}_cplm_test_predictions.tsv", encoding="utf-8"),
                               delimiter="\t"))
    toks = sum(int(r["src_tokens"]) for r in rows) - overhead * len(rows)
    return toks / sum(int(r["src_words"]) for r in rows)


fig, ax = plt.subplots(figsize=(3.3, 2.7))
seen = set()
for label, runs, fam, off in POINTS:
    x = fertility(runs[0], OVERHEAD[fam])
    vals = [A[r]["cplm"]["chrf"] for r in runs]
    y, sd = st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0)
    name, color = FAMILY[fam]
    ax.errorbar(x, y, yerr=sd or None, fmt="o", ms=5, color=color, ecolor="#555555", elinewidth=0.8,
                capsize=2, mec="white", mew=1.0, zorder=3)
    seen.add(fam)
    ax.annotate(label, (x, y), xytext=off, textcoords="offset points", fontsize=6, color="#333333", va="center")
ax.axhline(48.47, color="#888888", lw=0.8, ls="--", zorder=1)
ax.text(1.18, 49.5, "es$\\to$en control (mT5-small)", fontsize=6, color="#555555")
ax.set_xlabel("Maya tokens per word (lower = less fragmented)", fontsize=7)
ax.set_ylabel("ChrF, CPLM test", fontsize=7)
ax.set_xlim(1.15, 3.85)
ax.set_ylim(15, 53)
ax.tick_params(labelsize=6.5)
ax.grid(color="#e5e5e5", lw=0.5, zorder=0)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, color=c, mec="white", label=n) for n, c in FAMILY.values()],
          fontsize=6, loc="upper left", bbox_to_anchor=(0.0, 0.84), frameon=False, handletextpad=0.2)
fig.tight_layout()
fig.savefig("report_tex/fig_fertility_vs_chrf.pdf")
print("wrote report_tex/fig_fertility_vs_chrf.pdf")
