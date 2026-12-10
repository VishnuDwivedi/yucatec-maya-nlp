"""
Builds the Spanish->English control corpus for Baseline 2 (see docs/EXPERIMENT_LOG.md, Step 2).

Goal: a Spanish->English parallel set that matches CPLM Maya->Spanish in everything
except the source language, so mT5-small trained with the identical recipe isolates
the effect of the source language (and its tokenization).

Matching, per split (train/dev/test), against CPLM:
  * size        - exactly the same number of pairs (10,822 / 1,352 / 1,354)
  * domain mix  - CPLM is ~59% New Testament verses + ~41% Mexican legal text
                  (constitution etc.). Each CPLM pair is classified as "bible" if both
                  sides start with a verse number, else "legal". Control pairs come from
                  OPUS bible-uedin (New Testament only, CC0) and OPUS JRC-Acquis (EU
                  legislation) in the same proportions.
  * length      - each CPLM pair is matched to a control pair from the same domain whose
                  Spanish side falls in the same word-length bin, sampled without
                  replacement, so the Spanish length distribution matches per split.
  * verse nums  - CPLM bible lines keep the verse number glued to the start of both
                  sides (e.g. "34Sed sobrios..."), which a model can copy for free. Control
                  bible lines get their own verse number prepended the same way.

Output: data/raw/es_en_control/{train,dev,test}.{spanish,english} + manifest.json.
Raw OPUS downloads go to data/raw/es_en_control/_download/ (gitignored).
"""
import json
import random
import re
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

SEED = 576
CPLM_DIR = Path("data/raw/cplm_maya_spanish")
OUT_DIR = Path("data/raw/es_en_control")
DL_DIR = OUT_DIR / "_download"
OPUS = {
    "bible-uedin": "https://object.pouta.csc.fi/OPUS-bible-uedin/v1/moses/en-es.txt.zip",
    "JRC-Acquis": "https://object.pouta.csc.fi/OPUS-JRC-Acquis/v3.0/moses/en-es.txt.zip",
}
NT_BOOKS = {
    "MAT", "MAR", "LUK", "JOH", "ACT", "ROM", "1CO", "2CO", "GAL", "EPH", "PHI", "COL",
    "1TH", "2TH", "1TI", "2TI", "TIT", "PHM", "HEB", "JAM", "1PE", "2PE", "1JO", "2JO",
    "3JO", "JUD", "REV",
}
# Word-length bins (Spanish side), upper bounds inclusive.
BINS = [3, 6, 10, 15, 20, 25, 30, 40, 50, 70, 100, 10**9]
SPLITS = ["train", "dev", "test"]


def length_bin(text):
    n = len(text.split())
    return next(i for i, b in enumerate(BINS) if n <= b)


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f]


def download(name):
    target = DL_DIR / name
    if not target.exists():
        DL_DIR.mkdir(parents=True, exist_ok=True)
        zpath = DL_DIR / f"{name}.zip"
        print(f"Downloading {OPUS[name]}")
        urllib.request.urlretrieve(OPUS[name], zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(target)
    return target


def plausible_pair(es, en):
    """Drop empty, degenerate, or likely misaligned pairs."""
    if not es.strip() or not en.strip():
        return False
    les, len_ = len(es.split()), len(en.split())
    return 0.5 <= les / len_ <= 2.0 and es.strip() != en.strip()


def load_bible():
    d = download("bible-uedin")
    es = read_lines(d / "bible-uedin.en-es.es")
    en = read_lines(d / "bible-uedin.en-es.en")
    xml = (d / "bible-uedin.en-es.xml").read_text(encoding="utf-8")
    # One <link> per Moses line, in order; ids look like b.MAT.5.3.1 (book.chapter.verse.sent).
    # The file holds TWO alignment groups: English-WEB<->Spanish and English (KJV-style)<->
    # Spanish, so every Spanish verse appears twice with different English. Keeping both put
    # the same Spanish source in train and test with different references (v1 of this corpus,
    # job 3490511), so only the WEB group is used.
    links, groups = [], []
    for grp in re.split(r"(?=<linkGrp )", xml)[1:]:
        from_doc = re.search(r'fromDoc="([^"]*)"', grp).group(1)
        for m in re.findall(r'<link xtargets="([^";]*);([^"]*)"', grp):
            links.append(m)
            groups.append(from_doc)
    assert len(links) == len(es) == len(en), (len(links), len(es), len(en))
    nt, ot = [], []
    for (en_ids, _), grp, s, e in zip(links, groups, es, en):
        ids = en_ids.split()
        if "English-WEB" not in grp or not ids:
            continue
        _, book, _chapter, verse, _ = ids[0].split(".")
        if plausible_pair(s, e):
            (nt if book in NT_BOOKS else ot).append((f"{verse}{s.strip()}", f"{verse}{e.strip()}"))
    # NT alone (one English version, deduplicated) is slightly smaller than the 7,974 Bible
    # pairs CPLM needs across splits; OT verses are used only when an NT length bin runs out.
    return nt, ot


def load_legal():
    d = download("JRC-Acquis")
    es = read_lines(d / "JRC-Acquis.en-es.es")
    en = read_lines(d / "JRC-Acquis.en-es.en")
    assert len(es) == len(en)
    return [(s.strip(), e.strip()) for s, e in zip(es, en) if plausible_pair(s, e)]


def cplm_targets():
    """(domain, length_bin) for every CPLM pair, per split."""
    out = {}
    for split in SPLITS:
        maya = read_lines(CPLM_DIR / f"{split}.maya")
        spa = read_lines(CPLM_DIR / f"{split}.spanish")
        assert len(maya) == len(spa)
        out[split] = [
            ("bible" if re.match(r"^\d", m.strip()) and re.match(r"^\d", s.strip()) else "legal",
             length_bin(re.sub(r"^\d+\s?", "", s.strip())))
            for m, s in zip(maya, spa)
        ]
    return out


def main():
    rng = random.Random(SEED)
    nt, ot = load_bible()
    pools = {"bible": nt, "bible_ot": ot, "legal": load_legal()}
    # Bucket by (domain, length bin of the Spanish side without its verse number).
    # Deduplicated on the Spanish side, so no source sentence can land in two splits.
    buckets = defaultdict(list)
    seen_es = set()
    for domain, pairs in pools.items():
        for es, en in pairs:
            if es in seen_es:
                continue
            seen_es.add(es)
            buckets[(domain, length_bin(re.sub(r"^\d+", "", es)))].append((es, en))
    for b in buckets.values():
        rng.shuffle(b)

    targets = cplm_targets()
    manifest = {"seed": SEED, "sources": OPUS, "splits": {}}
    shortfalls = 0
    ot_used = 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        chosen = []
        for domain, lb in targets[split]:
            # Preference order: same domain + same length bin; for Bible, OT in the same bin;
            # then the nearest non-empty length bin (NT before OT for Bible).
            pools_in_order = [domain, "bible_ot"] if domain == "bible" else [domain]
            key = next(((p, lb) for p in pools_in_order if buckets[(p, lb)]), None)
            if key is None:
                shortfalls += 1
                cands = [k for k in list(buckets) if k[0] in pools_in_order and buckets[k]]
                key = min(cands, key=lambda k: (abs(k[1] - lb), pools_in_order.index(k[0])))
            ot_used += key[0] == "bible_ot"
            chosen.append((domain, *buckets[key].pop()))
        with open(OUT_DIR / f"{split}.spanish", "w", encoding="utf-8") as fs, \
             open(OUT_DIR / f"{split}.english", "w", encoding="utf-8") as fe:
            for _, es, en in chosen:
                fs.write(es + "\n")
                fe.write(en + "\n")
        n_bible = sum(d == "bible" for d, _, _ in chosen)
        manifest["splits"][split] = {
            "n_pairs": len(chosen),
            "n_bible": n_bible,
            "n_legal": len(chosen) - n_bible,
            "cplm_n_bible": sum(d == "bible" for d, _ in targets[split]),
            "mean_spanish_words": round(sum(len(es.split()) for _, es, _ in chosen) / len(chosen), 2),
        }
        print(split, manifest["splits"][split])
    manifest["length_bin_fallbacks"] = shortfalls
    manifest["bible_pairs_from_old_testament"] = ot_used
    manifest["version"] = 2
    manifest["v2_change"] = ("v1 kept both English Bible versions in bible-uedin, so ~40% of test "
                             "Spanish sources also occurred in train with a different English "
                             "reference. v2 uses only English-WEB and dedupes on the Spanish side.")
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_DIR}/ (length-bin fallbacks: {shortfalls})")


if __name__ == "__main__":
    main()
