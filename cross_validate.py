"""Run reproducible five-fold ablations on the development split only.

The held-out samples in ``splits.json['test']`` are deliberately never read.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import BUSIDataset
from models.resnet18 import get_resnet18_cbam


CONFIGS = {
    "baseline": {"use_cbam": False, "weighted_loss": False, "label": "ResNet18"},
    "weighted_loss": {"use_cbam": False, "weighted_loss": True, "label": "ResNet18 + Weighted Loss"},
    "cbam": {"use_cbam": True, "weighted_loss": False, "label": "ResNet18 + CBAM"},
    "cbam_weighted": {"use_cbam": True, "weighted_loss": True, "label": "ResNet18 + CBAM + Weighted Loss"},
}
CLASS_NAMES = ["normal", "benign", "malignant"]
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10), transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def class_weight_tensor(samples, device):
    labels = [label for _, label in samples]
    counts = np.bincount(labels, minlength=3)
    weights = len(labels) / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def evaluate(model, loader, criterion, device):
    model.eval(); losses = []; labels = []; predictions = []; probabilities = []
    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(device)); targets = targets.to(device)
            losses.append(criterion(logits, targets).item() * targets.size(0))
            labels.extend(targets.cpu().tolist()); predictions.extend(logits.argmax(1).cpu().tolist())
            probabilities.extend(torch.softmax(logits, 1).cpu().tolist())
    metrics = {
        "loss": sum(losses) / len(loader.dataset),
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "malignant_recall": recall_score(labels, predictions, labels=[2], average="macro", zero_division=0),
    }
    metrics["macro_ovr_auc"] = roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")
    return metrics


def train_fold(config, train_samples, val_samples, root_dir, args, fold):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = BUSIDataset(root_dir, TRAIN_TRANSFORM, train_samples)
    val_data = BUSIDataset(root_dir, EVAL_TRANSFORM, val_samples)
    generator = torch.Generator().manual_seed(args.seed + fold)
    train_loader = DataLoader(train_data, args.batch_size, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_data, args.batch_size, shuffle=False, num_workers=0)
    model = get_resnet18_cbam(use_cbam=config["use_cbam"]).to(device)
    weights = class_weight_tensor(train_samples, device) if config["weighted_loss"] else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    best_metrics = None; stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, targets in train_loader:
            optimizer.zero_grad(); logits = model(images.to(device)); loss = criterion(logits, targets.to(device))
            loss.backward(); optimizer.step()
        metrics = evaluate(model, val_loader, criterion, device)
        metrics["best_epoch"] = epoch
        scheduler.step(metrics["macro_f1"])
        if best_metrics is None or metrics["macro_f1"] > best_metrics["macro_f1"]:
            best_metrics = metrics.copy(); stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break
    best_metrics["fold"] = fold
    return best_metrics


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)


def run_config(name, config, dev_samples, root_dir, args):
    labels = [label for _, label in dev_samples]
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_rows = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(dev_samples, labels), start=1):
        seed_everything(args.seed + fold)
        train_samples = [dev_samples[index] for index in train_idx]
        val_samples = [dev_samples[index] for index in val_idx]
        metrics = train_fold(config, train_samples, val_samples, root_dir, args, fold)
        fold_rows.append(metrics)
        print(f"{name} | fold {fold}/{args.folds} | macro-F1={metrics['macro_f1']:.4f} | AUC={metrics['macro_ovr_auc']:.4f}")
    metric_names = ["accuracy", "macro_f1", "macro_ovr_auc", "malignant_recall", "best_epoch"]
    summary = {"configuration": name, "model": config["label"], "folds": args.folds}
    for metric in metric_names:
        values = np.array([row[metric] for row in fold_rows], dtype=float)
        summary[f"{metric}_mean"] = float(values.mean())
        summary[f"{metric}_std"] = float(values.std(ddof=1))
    output_dir = Path("experiments") / "cross_validation" / name
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "fold_metrics.csv", fold_rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=[*CONFIGS, "all"], default="all")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split = json.loads(Path("splits.json").read_text(encoding="utf-8"))
    dev_samples = split["train"] + split["val"]
    selected = CONFIGS.items() if args.config == "all" else [(args.config, CONFIGS[args.config])]
    summaries = [run_config(name, config, dev_samples, split["dataset_root"], args) for name, config in selected]
    Path("results").mkdir(exist_ok=True)
    write_csv(Path("results") / "cv_summary.csv", summaries)
    print("Saved cross-validation results to results/cv_summary.csv")


if __name__ == "__main__":
    main()
