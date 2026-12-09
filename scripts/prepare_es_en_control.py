"""
Builds the Spanish->English control corpus for Baseline 2 (see docs/NEXT_STEPS.md, Step 2).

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
    # One <link> per Moses line, in order; ids look like b.MAT.5.3.1 (book.chapter.verse.sent)
    links = re.findall(r'<link xtargets="([^";]*);([^"]*)"', xml)
    assert len(links) == len(es) == len(en), (len(links), len(es), len(en))
    pairs = []
    for (en_ids, _), s, e in zip(links, es, en):
        ids = en_ids.split()
        if not ids:
            continue
        _, book, _chapter, verse, _ = ids[0].split(".")
        if book in NT_BOOKS and plausible_pair(s, e):
            pairs.append((f"{verse}{s.strip()}", f"{verse}{e.strip()}"))
    return pairs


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
    pools = {"bible": load_bible(), "legal": load_legal()}
    # Bucket by (domain, length bin of the Spanish side without its verse number), deduplicated.
    buckets = defaultdict(list)
    for domain, pairs in pools.items():
        for es, en in dict.fromkeys(pairs):
            buckets[(domain, length_bin(re.sub(r"^\d+", "", es)))].append((es, en))
    for b in buckets.values():
        rng.shuffle(b)

    targets = cplm_targets()
    manifest = {"seed": SEED, "sources": OPUS, "splits": {}}
    shortfalls = 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        chosen = []
        for domain, lb in targets[split]:
            bucket = buckets[(domain, lb)]
            if not bucket:  # fall back to the nearest non-empty bin in the same domain
                shortfalls += 1
                lb = min((k[1] for k in buckets if k[0] == domain and buckets[k]),
                         key=lambda x: abs(x - lb))
                bucket = buckets[(domain, lb)]
            chosen.append((domain, *bucket.pop()))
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
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_DIR}/ (length-bin fallbacks: {shortfalls})")


if __name__ == "__main__":
    main()
