"""
Phase 2 Baseline 2: fine-tune mT5-small on a parallel corpus and report BLEU/ChrF on the
held-out test split. Defaults reproduce the original Maya -> Spanish run on CPLM
(job 1639176); the same script runs the Spanish -> English control (docs/EXPERIMENT_LOG.md,
Step 2) by pointing it at data/raw/es_en_control with different extensions/names.

Besides aggregate test metrics, it writes one row per test sentence (source, reference,
hypothesis, source token count, whether the source was truncated, sentence ChrF) so
sentence-level quality can be related to tokenization fertility and truncation.

Designed to run on a single GPU (ASU RC `sol` cluster, A100/L40/H100 partitions).
mT5-small (not mT5-base) is used deliberately for speed/cost, per the proposal's
own Phase 2 contingency ("GPU quota -> ASU RC cluster", scope to what fits).
"""
import argparse
import csv
import json
import os
import shutil

import evaluate
import numpy as np
import sacrebleu
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

MODEL_ID = "google/mt5-small"


def load_split(data_dir, split, src_ext, tgt_ext):
    with open(f"{data_dir}/{split}.{src_ext}", encoding="utf-8") as f:
        src = [l.strip() for l in f if l.strip()]
    with open(f"{data_dir}/{split}.{tgt_ext}", encoding="utf-8") as f:
        tgt = [l.strip() for l in f if l.strip()]
    assert len(src) == len(tgt), f"{split}: {src_ext}/{tgt_ext} line count mismatch"
    return Dataset.from_dict({"src": src, "tgt": tgt})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--model_id", default=MODEL_ID,
                    help="Model to fine-tune: a hub id or a local dir (e.g. a continued-pretrained "
                         "or vocabulary-extended mT5 from scripts/pretrain_mt5_maya.py / extend_mt5_vocab.py).")
    ap.add_argument("--nllb_src_lang", default=None,
                    help="NLLB models only: source language code. Yucatec Maya has none in NLLB-200, "
                         "so a placeholder code is used (see submit_mt5_experiment.sbatch).")
    ap.add_argument("--nllb_tgt_lang", default="spa_Latn", help="NLLB models only: target language code.")
    ap.add_argument("--data_dir", default="data/raw/cplm_maya_spanish")
    ap.add_argument("--src_ext", default="maya", help="File extension of the source side.")
    ap.add_argument("--tgt_ext", default="spanish", help="File extension of the target side.")
    ap.add_argument("--src_name", default="Maya", help="Source language name in the task prefix.")
    ap.add_argument("--tgt_name", default="Spanish", help="Target language name in the task prefix.")
    ap.add_argument("--max_src_len", type=int, default=128)
    ap.add_argument("--max_tgt_len", type=int, default=128)
    ap.add_argument("--output_dir", default="results/mt5_maya_es")
    ap.add_argument("--metrics_out", default="results/mt5_maya_es_test_metrics.json")
    ap.add_argument("--predictions_out", default="results/mt5_maya_es_test_predictions.tsv")
    ap.add_argument("--max_train_samples", type=int, default=None,
                    help="Cap train set size for a fast smoke-test run.")
    ap.add_argument("--max_eval_samples", type=int, default=None,
                    help="Cap dev/test set size for a fast smoke-test run.")
    ap.add_argument("--test_sets", nargs="+", default=None, metavar="NAME=DIR",
                    help="Evaluate on these test sets (each DIR/test.{src_ext,tgt_ext}) instead of "
                         "data_dir's test split. --metrics_out/--predictions_out must then contain "
                         "'{test}', which is replaced by NAME.")
    ap.add_argument("--seed", type=int, default=42,
                    help="Training seed (42 = the Trainer default used by all earlier runs).")
    ap.add_argument("--keep_checkpoints", action="store_true",
                    help="Keep output_dir checkpoints (3-14 GB per run). By default they are deleted once "
                         "metrics and predictions are written; 18 kept runs filled a 100 GB sol home dir.")
    ap.add_argument("--no_bf16", action="store_true",
                    help="Disable bf16 (local CPU smoke tests only; GPU runs use bf16).")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_id)
    if args.nllb_src_lang:
        # NLLB marks languages with special tokens instead of a text prefix.
        src_prefix = ""
        tokenizer.src_lang, tokenizer.tgt_lang = args.nllb_src_lang, args.nllb_tgt_lang
        model.generation_config.forced_bos_token_id = tokenizer.convert_tokens_to_ids(args.nllb_tgt_lang)
    else:
        src_prefix = f"translate {args.src_name} to {args.tgt_name}: "

    train_ds = load_split(args.data_dir, "train", args.src_ext, args.tgt_ext)
    dev_ds = load_split(args.data_dir, "dev", args.src_ext, args.tgt_ext)
    if args.test_sets:
        test_dirs = dict(t.split("=", 1) for t in args.test_sets)
        for path in (args.metrics_out, args.predictions_out):
            assert "{test}" in path, "--test_sets needs '{test}' in --metrics_out and --predictions_out"
    else:
        test_dirs = {None: args.data_dir}
    test_sets = {name: load_split(d, "test", args.src_ext, args.tgt_ext) for name, d in test_dirs.items()}
    if args.max_train_samples:
        train_ds = train_ds.select(range(min(args.max_train_samples, len(train_ds))))
    if args.max_eval_samples:
        dev_ds = dev_ds.select(range(min(args.max_eval_samples, len(dev_ds))))
        test_sets = {n: t.select(range(min(args.max_eval_samples, len(t)))) for n, t in test_sets.items()}

    def preprocess(batch):
        inputs = [src_prefix + s for s in batch["src"]]
        model_inputs = tokenizer(inputs, max_length=args.max_src_len, truncation=True)
        labels = tokenizer(text_target=batch["tgt"], max_length=args.max_tgt_len, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_tok = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    dev_tok = dev_ds.map(preprocess, batched=True, remove_columns=dev_ds.column_names)

    collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    bleu = evaluate.load("sacrebleu")
    chrf = evaluate.load("chrf")

    def decode(ids):
        ids = np.where(ids != -100, ids, tokenizer.pad_token_id)
        return tokenizer.batch_decode(ids, skip_special_tokens=True)

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = decode(preds)
        decoded_labels = decode(labels)
        bleu_score = bleu.compute(predictions=decoded_preds, references=[[l] for l in decoded_labels])
        chrf_score = chrf.compute(predictions=decoded_preds, references=[[l] for l in decoded_labels])
        return {"bleu": bleu_score["score"], "chrf": chrf_score["score"]}

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        predict_with_generate=True,
        generation_max_length=args.max_tgt_len,
        bf16=not args.no_bf16,
        seed=args.seed,
        logging_steps=50,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="chrf",
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=dev_tok,
        data_collator=collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    for name, test_ds in test_sets.items():
        metrics_out = args.metrics_out.replace("{test}", name) if name else args.metrics_out
        predictions_out = args.predictions_out.replace("{test}", name) if name else args.predictions_out
        test_tok = test_ds.map(preprocess, batched=True, remove_columns=test_ds.column_names)

        # predict() computes the same metrics as evaluate() and also returns the generations.
        test_out = trainer.predict(test_tok, metric_key_prefix="test")
        test_metrics = dict(test_out.metrics)
        preds = test_out.predictions[0] if isinstance(test_out.predictions, tuple) else test_out.predictions
        hyps = decode(preds)

        src_lens = [len(tokenizer(src_prefix + s)["input_ids"]) for s in test_ds["src"]]
        n_trunc = sum(n > args.max_src_len for n in src_lens)
        test_metrics["test_src_truncated"] = n_trunc
        test_metrics["test_src_truncated_frac"] = n_trunc / len(src_lens)
        test_metrics["test_set"] = test_dirs[name]
        test_metrics["_config"] = {k: v for k, v in vars(args).items()}

        os.makedirs(os.path.dirname(metrics_out) or ".", exist_ok=True)
        with open(metrics_out, "w", encoding="utf-8") as f:
            json.dump(test_metrics, f, indent=2)

        with open(predictions_out, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
            w.writerow(["idx", "source", "reference", "hypothesis",
                        "src_tokens", "src_words", "src_truncated", "sent_chrf"])
            for i, (s, r, h, n) in enumerate(zip(test_ds["src"], test_ds["tgt"], hyps, src_lens)):
                w.writerow([i, s, r, h, n, len(s.split()), int(n > args.max_src_len),
                            round(sacrebleu.sentence_chrf(h, [r]).score, 2)])

        print(f"Test metrics ({name or 'test'}):", test_metrics)
        print(f"Wrote {metrics_out} and {predictions_out}")

    if not args.keep_checkpoints:
        shutil.rmtree(args.output_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
