"""Live demo (CPU only, ~20 s): the tokenization tax on a Maya sentence, the glottal-stop fix,
and what each trained model actually output for that sentence.

    python3 scripts/demo.py                       # default example from the CCC test set
    python3 scripts/demo.py "Táan u bino'ob ich kool"
    python3 scripts/demo.py --index 200 --test cplm

Part 1 tokenizes the sentence with the original mT5 tokenizer and with two SentencePiece models
trained here on the Maya training text (default settings vs. pieces allowed to span the
glottal-stop apostrophe; the same settings scripts/extend_mt5_vocab.py uses).
Part 2 looks the sentence up in results/mt5_*_{test}_test_predictions.tsv and prints the
reference and each model's translation (models were trained on Sol; their per-sentence
outputs are committed, so no GPU is needed here).
"""
import argparse
import csv
import os
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")              # keep the demo screen readable
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import sentencepiece as spm
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

TRAIN_MAYA = "data/raw/combined_cplm_ccc/train.maya"
MODELS = [
    ("mT5-small", "s3_combined"),
    ("mT5-small + glottal vocab", "s4_tokext"),
    ("mT5-small + Maya pretraining", "s4_cpt"),
    ("mT5-base", "s5_mt5_base"),
    ("NLLB-200 600M", "s4_nllb"),
]


def show(name, pieces, n_words):
    print(f"  {name:34s} {len(pieces):3d} tokens  ({len(pieces) / n_words:.2f}/word)")
    print("    " + " | ".join(pieces))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sentence", nargs="?", help="Maya sentence (must be in the chosen test set for Part 2)")
    ap.add_argument("--test", default="ccc", choices=["ccc", "cplm"])
    ap.add_argument("--index", type=int, default=3, help="Test-set row to use when no sentence is given")
    args = ap.parse_args()

    rows = {m: list(csv.DictReader(open(f"results/mt5_{run}_{args.test}_test_predictions.tsv", encoding="utf-8"),
                                    delimiter="\t"))
            for _, run in MODELS for m in [run]}
    first = rows[MODELS[0][1]]
    if args.sentence:
        idx = next((i for i, r in enumerate(first) if r["source"].strip() == args.sentence.strip()), None)
        src = args.sentence
    else:
        idx = args.index
        src = first[idx]["source"]
    n_words = len(src.split())

    print("=" * 78)
    print(f"INPUT  Maya sentence ({args.test.upper()} test set, row {idx}, never seen in training):")
    print(f"       {src}")
    print("=" * 78)
    print("\nSTEP 1  Tokenization: how many pieces does the model see?  (RQ1, RQ3a)")
    print("        Runs live here. Same as scripts/tokenization_benchmark.py and extend_mt5_vocab.py.\n")
    mt5 = AutoTokenizer.from_pretrained("google/mt5-small", legacy=True)
    show("original mT5 tokenizer", mt5.tokenize(src), n_words)
    with tempfile.TemporaryDirectory() as d:
        for label, glottal in [("Maya pieces, default settings", False),
                               ("Maya pieces spanning glottal stop", True)]:
            prefix = os.path.join(d, "g" if glottal else "s")
            spm.SentencePieceTrainer.train(input=TRAIN_MAYA, model_prefix=prefix, vocab_size=8000,
                                           model_type="unigram", character_coverage=1.0,
                                           split_by_unicode_script=not glottal, minloglevel=2)
            sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
            show(label, sp.encode(src, out_type=str), n_words)

    print("\nSTEP 2  Translation by each fine-tuned model  (RQ3b)")
    print("        Models were trained on the ASU Sol cluster (scripts/finetune_mt5.py); their outputs")
    print(f"        are read from results/mt5_<run>_{args.test}_test_predictions.tsv.\n")
    if idx is None:
        print("  (sentence not in the test set; Step 2 needs a test sentence, e.g. run without arguments)")
        return
    print("OUTPUT  Spanish translation                                  sentence ChrF")
    print(f"  {'reference':30s} {first[idx]['reference']}")
    for label, run in MODELS:
        r = rows[run][idx]
        print(f"  {label:30s} {r['hypothesis']:38s} {float(r['sent_chrf']):6.1f}")
    print()


if __name__ == "__main__":
    sys.exit(main())
