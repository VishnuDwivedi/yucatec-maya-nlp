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
