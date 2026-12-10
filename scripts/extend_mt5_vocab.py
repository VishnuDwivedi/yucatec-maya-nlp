"""
Step 4b (docs/EXPERIMENT_LOG.md): extend mT5's SentencePiece vocabulary with Maya subwords.

1. Train a unigram SentencePiece model on the Maya side of the TRAINING data only
   (CPLM train + YUA-ES-CCC context-split train; no dev/test text).
2. Take its pieces that are not already in mT5's vocabulary (multi-character only) and append
   them to mT5's spiece.model with their Maya-model scores. In mT5 the 100 sentinel tokens are
   ordinary pieces at ids 250000-250099, so appending after id 250099 leaves every existing
   token id unchanged.
3. Report tokens/word before and after on Maya and Spanish dev text
   (results/tokenizer_extension_stats.json): Maya should drop, Spanish should barely move.
4. With --model_out: resize mT5-small's input embeddings and LM head; each new row is the mean
   of the old rows for the pieces the ORIGINAL tokenizer splits that string into.

Usage:
  python scripts/extend_mt5_vocab.py --tok_out /tmp/mt5_maya_tok                 # stats only
  python scripts/extend_mt5_vocab.py --tok_out DIR --model_out ~/models/mt5-small-maya-ext
"""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

BASE = "google/mt5-small"
MAYA_TRAIN = ["data/raw/cplm_maya_spanish/train.maya", "data/raw/yua_es_ccc_split/train.maya"]
EVAL_SETS = {
    "maya_cplm_dev": "data/raw/cplm_maya_spanish/dev.maya",
    "maya_ccc_dev": "data/raw/yua_es_ccc_split/dev.maya",
    "spanish_cplm_dev": "data/raw/cplm_maya_spanish/dev.spanish",
    "spanish_ccc_dev": "data/raw/yua_es_ccc_split/dev.spanish",
}
NORMAL_PIECE = 1  # sentencepiece ModelProto.SentencePiece.Type.NORMAL


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def tokens_per_word(tok, lines):
    return sum(len(tok.tokenize(l)) for l in lines) / sum(len(l.split()) for l in lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maya_vocab_size", type=int, default=8000)
    ap.add_argument("--glottal_in_pieces", action="store_true",
                    help="Let learned pieces span the glottal stop (apostrophe), which Maya writes as a "
                         "letter but SentencePiece's default script splitting treats as punctuation.")
    ap.add_argument("--tok_out", required=True, help="Directory for the extended tokenizer.")
    ap.add_argument("--model_out", default=None, help="If set, also write a resized mT5-small here.")
    ap.add_argument("--stats_out", default="results/tokenizer_extension_stats.json")
    args = ap.parse_args()

    base_spm_path = hf_hub_download(BASE, "spiece.model")
    base_proto = sp_pb2.ModelProto()
    base_proto.ParseFromString(Path(base_spm_path).read_bytes())
    base_pieces = {p.piece for p in base_proto.pieces}
    n_base = len(base_proto.pieces)

    # 1. Maya-only unigram model, same normalisation as mT5.
    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "maya_train.txt"
        corpus.write_text("\n".join(l for p in MAYA_TRAIN for l in read_lines(p)), encoding="utf-8")
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=f"{tmp}/maya", vocab_size=args.maya_vocab_size,
            model_type="unigram", character_coverage=1.0,
            normalization_rule_name=base_proto.normalizer_spec.name,
            num_threads=1, seed_sentencepiece_size=1000000, shuffle_input_sentence=False,
            split_by_unicode_script=not args.glottal_in_pieces,
        )
        maya_proto = sp_pb2.ModelProto()
        maya_proto.ParseFromString(Path(f"{tmp}/maya.model").read_bytes())

    # 2. Append new multi-character pieces.
    new = [p for p in maya_proto.pieces
           if p.type == NORMAL_PIECE and p.piece not in base_pieces and len(p.piece.lstrip("▁")) >= 2]
    ext_proto = sp_pb2.ModelProto()
    ext_proto.CopyFrom(base_proto)
    for p in new:
        q = ext_proto.pieces.add()
        q.piece, q.score, q.type = p.piece, p.score, NORMAL_PIECE

    tok_out = Path(args.tok_out)
    tok_out.mkdir(parents=True, exist_ok=True)
    (tok_out / "spiece.model").write_bytes(ext_proto.SerializeToString())
    # config.json tells AutoTokenizer this is an mT5 tokenizer (mT5's tokenizer_config.json has
    # no tokenizer_class; without it, loading only worked when the dir name contained "mt5").
    for f in ("tokenizer_config.json", "special_tokens_map.json", "config.json"):
        shutil.copy(hf_hub_download(BASE, f), tok_out / f)
    base_tok = AutoTokenizer.from_pretrained(BASE)
    ext_tok = AutoTokenizer.from_pretrained(str(tok_out))
    ext_tok.save_pretrained(str(tok_out))  # also writes tokenizer.json
    assert len(ext_tok) == n_base + len(new), (len(ext_tok), n_base, len(new))
    for k in (0, 99):  # sentinels keep their ids
        s = f"▁<extra_id_{k}>"
        assert ext_tok.convert_tokens_to_ids(s) == base_tok.convert_tokens_to_ids(s) == 250099 - k

    # 3. Fertility before/after.
    stats = {"n_base_pieces": n_base, "n_new_pieces": len(new),
             "glottal_in_pieces": args.glottal_in_pieces,
             "maya_vocab_size": args.maya_vocab_size, "tokens_per_word": {}}
    for name, path in EVAL_SETS.items():
        lines = read_lines(path)
        b, e = tokens_per_word(base_tok, lines), tokens_per_word(ext_tok, lines)
        stats["tokens_per_word"][name] = {"base": round(b, 3), "extended": round(e, 3),
                                          "change_pct": round(100 * (e - b) / b, 1)}
    stats["example_new_pieces"] = [p.piece for p in new[:40]]
    sample = read_lines(EVAL_SETS["maya_cplm_dev"])[5]
    stats["example"] = {"text": sample, "base": base_tok.tokenize(sample), "extended": ext_tok.tokenize(sample)}
    os.makedirs(os.path.dirname(args.stats_out) or ".", exist_ok=True)
    Path(args.stats_out).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "example_new_pieces"}, indent=2, ensure_ascii=False))

    # 4. Resized model.
    if args.model_out:
        import torch
        from transformers import AutoModelForSeq2SeqLM
        base_sp = spm.SentencePieceProcessor(model_proto=base_proto.SerializeToString())
        space_id = base_sp.piece_to_id("▁")
        model = AutoModelForSeq2SeqLM.from_pretrained(BASE)
        old_in = model.get_input_embeddings().weight.data.clone()
        old_out = model.get_output_embeddings().weight.data.clone()
        new_size = ((n_base + len(new) + 127) // 128) * 128
        model.resize_token_embeddings(new_size)
        emb_in = model.get_input_embeddings().weight.data
        emb_out = model.get_output_embeddings().weight.data
        emb_in[:old_in.shape[0]] = old_in
        emb_out[:old_out.shape[0]] = old_out
        with torch.no_grad():
            for i, p in enumerate(new):
                ids = base_sp.encode(p.piece.replace("▁", " "))
                if not p.piece.startswith("▁") and ids and ids[0] == space_id:
                    ids = ids[1:]  # continuation piece: drop the word-boundary marker
                ids = ids or [base_sp.unk_id()]
                emb_in[n_base + i] = old_in[ids].mean(0)
                emb_out[n_base + i] = old_out[ids].mean(0)
        model.save_pretrained(args.model_out)
        ext_tok.save_pretrained(args.model_out)
        print(f"Wrote resized model ({new_size} rows, {len(new)} new pieces) to {args.model_out}")


if __name__ == "__main__":
    main()
