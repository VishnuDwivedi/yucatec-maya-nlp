"""
Step 4a (docs/EXPERIMENT_LOG.md): continued pretraining of mT5 on Maya text before fine-tuning.

Objective: T5 span corruption (the objective mT5 was pretrained with). 15% of tokens in each
sentence are masked in spans of mean length 3; each span is replaced by a sentinel token in the
input, and the target lists the sentinels followed by the tokens they replaced.

Data: only the Maya side of the TRAINING splits (CPLM train + YUA-ES-CCC context-split train,
22,318 sentences). OPUS has only ~2.6k lines of other monolingual Yucatec Maya (UI strings), so
no meaningful extra text exists here; this is in-domain ("task-adaptive") pretraining. It tests
whether more exposure to Maya *via the pretraining objective* helps, not whether more Maya
text does.

Usage:
  python scripts/pretrain_mt5_maya.py --model_id google/mt5-small --out_dir ~/models/mt5-cpt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Trainer, TrainingArguments

MAYA_TRAIN = ["data/raw/cplm_maya_spanish/train.maya", "data/raw/yua_es_ccc_split/train.maya"]


def random_spans_noise_mask(length, noise_density, mean_span, rng):
    """Boolean mask of noise positions, as in the T5 reference implementation."""
    num_noise = int(np.round(length * noise_density))
    num_noise = min(max(num_noise, 1), length - 1)
    num_spans = max(int(np.round(num_noise / mean_span)), 1)
    num_nonnoise = length - num_noise

    def segment(num_items, num_segments):
        mask = np.arange(num_items - 1) < (num_segments - 1)
        rng.shuffle(mask)
        first = np.pad(mask, [[1, 0]])
        _, lengths = np.unique(np.cumsum(first), return_counts=True)
        return lengths

    noise_lengths = segment(num_noise, num_spans)
    nonnoise_lengths = segment(num_nonnoise, num_spans)
    interleaved = np.stack([nonnoise_lengths, noise_lengths], axis=1).reshape(-1)
    starts = np.cumsum(interleaved)[:-1]
    indicator = np.zeros(length, dtype=np.int64)
    indicator[starts] = 1
    return (np.cumsum(indicator) % 2 == 1)[:length]


class SpanCorruptionCollator:
    def __init__(self, tokenizer, noise_density, mean_span, seed):
        self.tok = tokenizer
        self.noise_density, self.mean_span = noise_density, mean_span
        self.rng = np.random.default_rng(seed)
        # mT5 sentinels are ordinary vocabulary pieces "▁<extra_id_k>".
        self.sentinels = [tokenizer.convert_tokens_to_ids(f"▁<extra_id_{k}>") for k in range(100)]
        assert tokenizer.unk_token_id not in self.sentinels

    def corrupt(self, ids):
        ids = list(ids)
        if len(ids) < 2:
            return ids + [self.tok.eos_token_id], [self.sentinels[0], self.tok.eos_token_id]
        mask = random_spans_noise_mask(len(ids), self.noise_density, self.mean_span, self.rng)
        inp, tgt, k, prev = [], [], 0, False
        for tid, m in zip(ids, mask):
            if m:
                if not prev:
                    inp.append(self.sentinels[k])
                    tgt.append(self.sentinels[k])
                    k += 1
                tgt.append(tid)
            else:
                inp.append(tid)
            prev = m
        return inp + [self.tok.eos_token_id], tgt + [self.tok.eos_token_id]

    def __call__(self, batch):
        pairs = [self.corrupt(b["input_ids"]) for b in batch]
        max_in = max(len(i) for i, _ in pairs)
        max_tg = max(len(t) for _, t in pairs)
        pad = self.tok.pad_token_id
        input_ids = torch.tensor([i + [pad] * (max_in - len(i)) for i, _ in pairs])
        attention = (input_ids != pad).long()
        labels = torch.tensor([t + [-100] * (max_tg - len(t)) for _, t in pairs])
        return {"input_ids": input_ids, "attention_mask": attention, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="google/mt5-small")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--noise_density", type=float, default=0.15)
    ap.add_argument("--mean_span", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=576)
    ap.add_argument("--max_train_samples", type=int, default=None)
    ap.add_argument("--no_bf16", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_id)
    lines = [l.strip() for p in MAYA_TRAIN for l in open(p, encoding="utf-8") if l.strip()]
    if args.max_train_samples:
        lines = lines[:args.max_train_samples]
    ds = Dataset.from_dict({"text": lines}).map(
        lambda b: {"input_ids": tok(b["text"], add_special_tokens=False, truncation=True,
                                    max_length=args.max_len - 1)["input_ids"]},
        batched=True, remove_columns=["text"])

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"{args.out_dir}_ckpt", per_device_train_batch_size=args.batch_size,
            num_train_epochs=args.epochs, learning_rate=args.lr, bf16=not args.no_bf16,
            logging_steps=100, save_strategy="no", report_to=[], seed=args.seed,
            remove_unused_columns=False,
        ),
        train_dataset=ds,
        data_collator=SpanCorruptionCollator(tok, args.noise_density, args.mean_span, args.seed),
    )
    result = trainer.train()
    model.save_pretrained(args.out_dir)
    tok.save_pretrained(args.out_dir)
    info = {"config": vars(args), "n_sentences": len(lines), "train_loss": result.training_loss,
            "loss_history": [h for h in trainer.state.log_history if "loss" in h]}
    Path(args.out_dir, "pretrain_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Saved continued-pretrained model to {args.out_dir} (final train loss {result.training_loss:.3f})")


if __name__ == "__main__":
    main()
