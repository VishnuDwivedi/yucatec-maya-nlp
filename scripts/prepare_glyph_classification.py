"""
Phase 3 start: build a word-class classification dataset from the Classic
Maya glyph sign catalog (mayacorpus.org, via data/raw/maya_sign_catalog/).

Filters maya_sign_catalog.csv down to rows with a single, unambiguous
word_class label and a usable image_url, restricts to classes with enough
examples to support stratified 5-fold cross-validation, downloads each
glyph image locally, and writes a manifest for the training script.
"""
import csv
import os
import time
from collections import Counter

import requests

CATALOG_DIR = "data/raw/maya_sign_catalog"
CATALOG_CSV = f"{CATALOG_DIR}/maya_sign_catalog.csv"
IMAGES_DIR = f"{CATALOG_DIR}/images"
MANIFEST_CSV = f"{CATALOG_DIR}/glyph_classification_manifest.csv"

MIN_EXAMPLES_PER_CLASS = 14  # need >=5 per class for stratified 5-fold CV
MAX_RETRIES = 3
TIMEOUT_S = 15


def is_clean_label(word_class):
    wc = word_class.strip()
    if not wc:
        return False
    if "?" in wc or ";" in wc or "+" in wc or "/" in wc:
        return False
    return True


def download_image(url, dest_path):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, timeout=TIMEOUT_S)
            resp.raise_for_status()
            with open(dest_path, "wb") as f:
                f.write(resp.content)
            return True
        except requests.RequestException as e:
            if attempt == MAX_RETRIES:
                print(f"  FAILED ({e}): {url}")
                return False
            time.sleep(1)
    return False


def main():
    os.makedirs(IMAGES_DIR, exist_ok=True)

    with open(CATALOG_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    clean = [
        r for r in rows
        if is_clean_label(r["word_class"]) and r["image_url"].strip()
    ]
    class_counts = Counter(r["word_class"].strip() for r in clean)
    keep_classes = {c for c, n in class_counts.items() if n >= MIN_EXAMPLES_PER_CLASS}
    dropped_classes = {c: n for c, n in class_counts.items() if n < MIN_EXAMPLES_PER_CLASS}

    usable = [r for r in clean if r["word_class"].strip() in keep_classes]

    print(f"Total catalog rows: {len(rows)}")
    print(f"Clean single-label rows with image_url: {len(clean)}")
    print(f"Classes kept (>= {MIN_EXAMPLES_PER_CLASS} examples): {sorted(keep_classes)}")
    print(f"Classes dropped (too few examples): {dropped_classes}")
    print(f"Usable rows before download: {len(usable)}")

    manifest_rows = []
    n_downloaded, n_skipped, n_failed = 0, 0, 0
    for r in usable:
        codeid = r["codeid"].strip()
        dest = f"{IMAGES_DIR}/{codeid}.png"
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            n_skipped += 1
        elif download_image(r["image_url"].strip(), dest):
            n_downloaded += 1
        else:
            n_failed += 1
            continue
        manifest_rows.append({
            "codeid": codeid,
            "image_path": dest,
            "word_class": r["word_class"].strip(),
        })

    with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["codeid", "image_path", "word_class"])
        w.writeheader()
        w.writerows(manifest_rows)

    print(f"\nDownloaded: {n_downloaded}, already cached: {n_skipped}, failed: {n_failed}")
    print(f"Manifest written: {MANIFEST_CSV} ({len(manifest_rows)} rows)")


if __name__ == "__main__":
    main()
