"""
Phase 3 start: transfer-learning classifier for Classic Maya glyph word_class
(noun/verb/numeral/etc.), trained on the manifest produced by
prepare_glyph_classification.py, evaluated with stratified 5-fold CV.

Compares a fine-tuned ImageNet-pretrained ResNet18 against a majority-class
baseline, fold by fold, so any improvement is explicit rather than assumed.
"""
import argparse
import csv
import json

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

MANIFEST_CSV = "data/raw/maya_sign_catalog/glyph_classification_manifest.csv"
OUTPUT_JSON = "results/glyph_classification_cv_metrics.json"
N_SPLITS = 5
SEED = 42

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class GlyphDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


def build_model(n_classes, device):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for name, param in model.named_parameters():
        if not name.startswith("layer4") and not name.startswith("fc"):
            param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model.to(device)


def train_fold(model, train_loader, device, epochs, lr):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        print(f"    epoch {epoch + 1}/{epochs}  loss={total_loss / len(train_loader.dataset):.4f}")
    return model


def evaluate(model, loader, device):
    model.eval()
    preds, truth = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x).argmax(dim=1).cpu().numpy()
            preds.extend(pred.tolist())
            truth.extend(y.numpy().tolist())
    return np.array(preds), np.array(truth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    with open(MANIFEST_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    classes = sorted({r["word_class"] for r in rows})
    class_to_id = {c: i for i, c in enumerate(classes)}
    paths = [r["image_path"] for r in rows]
    labels = np.array([class_to_id[r["word_class"]] for r in rows])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Total examples: {len(labels)}")

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    fold_results = []
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(paths, labels)):
        print(f"\n== Fold {fold_idx + 1}/{N_SPLITS} ==")
        train_paths = [paths[i] for i in train_idx]
        train_labels = labels[train_idx]
        test_paths = [paths[i] for i in test_idx]
        test_labels = labels[test_idx]

        train_ds = GlyphDataset(train_paths, train_labels, TRAIN_TRANSFORM)
        test_ds = GlyphDataset(test_paths, test_labels, EVAL_TRANSFORM)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

        model = build_model(len(classes), device)
        model = train_fold(model, train_loader, device, args.epochs, args.lr)
        preds, truth = evaluate(model, test_loader, device)

        acc = accuracy_score(truth, preds)
        macro_f1 = f1_score(truth, preds, average="macro", zero_division=0)
        precision, recall, f1, support = precision_recall_fscore_support(
            truth, preds, labels=list(range(len(classes))), zero_division=0
        )

        majority_class = np.bincount(train_labels).argmax()
        baseline_preds = np.full_like(test_labels, majority_class)
        baseline_acc = accuracy_score(test_labels, baseline_preds)
        baseline_macro_f1 = f1_score(test_labels, baseline_preds, average="macro", zero_division=0)

        print(f"  model: acc={acc:.4f} macro_f1={macro_f1:.4f}")
        print(f"  majority-class baseline: acc={baseline_acc:.4f} macro_f1={baseline_macro_f1:.4f}")

        fold_results.append({
            "fold": fold_idx + 1,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "model_accuracy": acc,
            "model_macro_f1": macro_f1,
            "baseline_accuracy": baseline_acc,
            "baseline_macro_f1": baseline_macro_f1,
            "per_class": {
                classes[i]: {
                    "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1": float(f1[i]),
                    "support": int(support[i]),
                }
                for i in range(len(classes))
            },
        })

    model_accs = [r["model_accuracy"] for r in fold_results]
    model_f1s = [r["model_macro_f1"] for r in fold_results]
    baseline_accs = [r["baseline_accuracy"] for r in fold_results]
    baseline_f1s = [r["baseline_macro_f1"] for r in fold_results]

    summary = {
        "n_splits": N_SPLITS,
        "n_classes": len(classes),
        "classes": classes,
        "n_examples": len(labels),
        "model_accuracy_mean": float(np.mean(model_accs)),
        "model_accuracy_std": float(np.std(model_accs)),
        "model_macro_f1_mean": float(np.mean(model_f1s)),
        "model_macro_f1_std": float(np.std(model_f1s)),
        "baseline_accuracy_mean": float(np.mean(baseline_accs)),
        "baseline_accuracy_std": float(np.std(baseline_accs)),
        "baseline_macro_f1_mean": float(np.mean(baseline_f1s)),
        "baseline_macro_f1_std": float(np.std(baseline_f1s)),
        "folds": fold_results,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n== Summary across folds ==")
    print(f"Model:    acc={summary['model_accuracy_mean']:.4f} ± {summary['model_accuracy_std']:.4f}  "
          f"macro_f1={summary['model_macro_f1_mean']:.4f} ± {summary['model_macro_f1_std']:.4f}")
    print(f"Baseline: acc={summary['baseline_accuracy_mean']:.4f} ± {summary['baseline_accuracy_std']:.4f}  "
          f"macro_f1={summary['baseline_macro_f1_mean']:.4f} ± {summary['baseline_macro_f1_std']:.4f}")
    print(f"Written: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
