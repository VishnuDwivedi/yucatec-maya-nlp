"""
Step 3 data (docs/EXPERIMENT_LOG.md): a leakage-safe train/dev/test split of YUA-ES-CCC, and the
combined CPLM + CCC training set.

Why split by communicative context and not by phrase: YUA-ES-CCC is built from conjugation
paradigms ("Táan in/a/u bin koonol tu k'íiwikil koonol" = I/you/he am/are/is going to sell at
the market ...), and the same sentence frames recur across paradigms: ~24% of sampled phrases
have a >=80%-word-overlap near-duplicate outside their own paradigm. A random phrase split would
put near-copies of test sentences in train. Instead whole contexts (topics) are held out, and
semantically related contexts are kept on the same side (the two "age" contexts, the two
"house" contexts, place/origin/residence, the two marital-status contexts, pets + local fauna).
Test therefore measures generalisation to unseen everyday topics; shared grammar still
transfers, which is legitimate.

After the context split, any dev/test pair whose Maya side also occurs verbatim in train (CCC
train or CPLM train) is dropped, and CCC train pairs whose Maya side occurs in the CPLM
dev/test sets are dropped, so the combined model cannot see either test set.

Outputs:
  data/raw/yua_es_ccc_split/{train,dev,test}.{maya,spanish} + manifest.json
  data/raw/combined_cplm_ccc/{train,dev}.{maya,spanish} + manifest.json
    (combined has no test split: combined models are evaluated on the CPLM and CCC test sets
     separately, see finetune_mt5.py --test_sets)
"""
import csv
import json
from pathlib import Path

CCC_TSV = Path("data/raw/yua_es_ccc/YUA_ES_communicative_contexts_corpus_v1.tsv")
CPLM_DIR = Path("data/raw/cplm_maya_spanish")
SPLIT_DIR = Path("data/raw/yua_es_ccc_split")
COMBINED_DIR = Path("data/raw/combined_cplm_ccc")

TEST_CONTEXTS = {
    "COMMC0004",  # kool - Milpa (459)
    "COMMC0007",  # bixumaankiin - Clima y transcurso del dia (430)
    "COMMC0023",  # meyaj - Trabajo y oficios (232)
    "COMMC0029",  # xiimbal - Viajar y desplazamientos (197)
    "COMMC0027",  # tsoolil - Descripcion fisica (270)
}
DEV_CONTEXTS = {
    "COMMC0002",  # paarkee - Parque (464)
    "COMMC0030",  # alak - Mascotas y animales domesticos (304)
    "COMMC0031",  # balche - Fauna local (480)
}


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f]


def write_split(out_dir, split, pairs):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{split}.maya", "w", encoding="utf-8") as fm, \
         open(out_dir / f"{split}.spanish", "w", encoding="utf-8") as fs:
        for m, s in pairs:
            fm.write(m + "\n")
            fs.write(s + "\n")


def main():
    with open(CCC_TSV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    split_of = lambda ctx: "test" if ctx in TEST_CONTEXTS else "dev" if ctx in DEV_CONTEXTS else "train"
    ccc = {"train": [], "dev": [], "test": []}
    for r in rows:
        m, s = r["YUA"].strip(), r["ES"].strip()
        if m and s:
            ccc[split_of(r["Communicative_Context"])].append((m, s))
    raw_counts = {k: len(v) for k, v in ccc.items()}

    cplm = {sp: list(zip(read_lines(CPLM_DIR / f"{sp}.maya"), read_lines(CPLM_DIR / f"{sp}.spanish")))
            for sp in ("train", "dev", "test")}
    cplm_train_src = {m for m, _ in cplm["train"]}
    cplm_eval_src = {m for sp in ("dev", "test") for m, _ in cplm[sp]}

    # CCC train must not contain any CPLM dev/test source.
    dropped = {}
    before = len(ccc["train"])
    ccc["train"] = [(m, s) for m, s in ccc["train"] if m not in cplm_eval_src]
    dropped["train_in_cplm_dev_test"] = before - len(ccc["train"])
    # CCC dev/test must not contain any source seen in CCC train or CPLM train.
    seen = {m for m, _ in ccc["train"]} | cplm_train_src
    for sp in ("dev", "test"):
        before = len(ccc[sp])
        ccc[sp] = [(m, s) for m, s in ccc[sp] if m not in seen]
        dropped[f"{sp}_seen_in_train"] = before - len(ccc[sp])
    # Dev and test must not share sources either.
    test_src = {m for m, _ in ccc["test"]}
    before = len(ccc["dev"])
    ccc["dev"] = [(m, s) for m, s in ccc["dev"] if m not in test_src]
    dropped["dev_in_test"] = before - len(ccc["dev"])

    for sp, pairs in ccc.items():
        write_split(SPLIT_DIR, sp, pairs)
    words = lambda pairs: round(sum(len(m.split()) for m, _ in pairs) / max(len(pairs), 1), 2)
    (SPLIT_DIR / "manifest.json").write_text(json.dumps({
        "source": str(CCC_TSV),
        "split_unit": "communicative context",
        "test_contexts": sorted(TEST_CONTEXTS),
        "dev_contexts": sorted(DEV_CONTEXTS),
        "pairs_before_dedup": raw_counts,
        "dropped": dropped,
        "pairs": {sp: len(p) for sp, p in ccc.items()},
        "mean_maya_words": {sp: words(p) for sp, p in ccc.items()},
    }, indent=2), encoding="utf-8")

    combined = {sp: cplm[sp] + ccc[sp] for sp in ("train", "dev")}
    for sp, pairs in combined.items():
        write_split(COMBINED_DIR, sp, pairs)
    (COMBINED_DIR / "manifest.json").write_text(json.dumps({
        "train": {"cplm": len(cplm["train"]), "ccc": len(ccc["train"]), "total": len(combined["train"])},
        "dev": {"cplm": len(cplm["dev"]), "ccc": len(ccc["dev"]), "total": len(combined["dev"])},
        "test": "none: evaluate on data/raw/cplm_maya_spanish and data/raw/yua_es_ccc_split test sets",
    }, indent=2), encoding="utf-8")

    print("CCC split:", {sp: len(p) for sp, p in ccc.items()}, "dropped:", dropped)
    print("Combined:", {sp: len(p) for sp, p in combined.items()})


if __name__ == "__main__":
    main()
