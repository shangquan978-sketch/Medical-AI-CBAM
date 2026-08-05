"""Train ResNet18-CBAM with reproducible splits and validation selection."""

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import BUSIDataset
from models.resnet18 import get_resnet18_cbam


SEED = 42
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 3e-4
PATIENCE = 10
SPLIT_PATH = Path("splits.json")
RESULTS_DIR = Path("results")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model, loader, criterion):
    model.eval()
    losses, labels, predictions = [], [], []
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(DEVICE), targets.to(DEVICE)
            logits = model(images)
            losses.append(criterion(logits, targets).item() * targets.size(0))
            labels.extend(targets.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return {
        "loss": sum(losses) / len(loader.dataset),
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
    }


def main():
    if not SPLIT_PATH.exists():
        raise FileNotFoundError("Run `python split_dataset.py` before training.")
    seed_everything(SEED)
    RESULTS_DIR.mkdir(exist_ok=True)
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    root_dir = split["dataset_root"]
    train_dataset = BUSIDataset(root_dir, TRAIN_TRANSFORM, split["train"])
    val_dataset = BUSIDataset(root_dir, EVAL_TRANSFORM, split["val"])
    loader_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_dataset, BATCH_SIZE, shuffle=True, num_workers=0, generator=loader_generator)
    val_loader = DataLoader(val_dataset, BATCH_SIZE, shuffle=False, num_workers=0)

    train_labels = [label for _, label in split["train"]]
    class_counts = np.bincount(train_labels, minlength=3)
    class_weights = len(train_labels) / (len(class_counts) * class_counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=DEVICE))
    model = get_resnet18_cbam().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    best_f1, no_improvement = -1.0, 0
    history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": [], "val_macro_f1": []}
    print(f"Device: {DEVICE}; train={len(train_dataset)}, val={len(val_dataset)}; class weights={class_weights.round(3)}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, labels, predictions = 0.0, [], []
        for images, targets in train_loader:
            images, targets = images.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * targets.size(0)
            labels.extend(targets.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())

        train_loss = running_loss / len(train_dataset)
        train_accuracy = accuracy_score(labels, predictions)
        val = evaluate(model, val_loader, criterion)
        for key, value in (("train_loss", train_loss), ("train_accuracy", train_accuracy), ("val_loss", val["loss"]), ("val_accuracy", val["accuracy"]), ("val_macro_f1", val["macro_f1"])):
            history[key].append(value)
        print(f"Epoch {epoch:02d}/{EPOCHS} | train loss={train_loss:.4f}, acc={train_accuracy:.4f} | val loss={val['loss']:.4f}, acc={val['accuracy']:.4f}, macro-F1={val['macro_f1']:.4f}")
        scheduler.step(val["macro_f1"])

        if val["macro_f1"] > best_f1:
            best_f1, no_improvement = val["macro_f1"], 0
            torch.save(model.state_dict(), RESULTS_DIR / "best_model_cbam.pth")
        else:
            no_improvement += 1
            if no_improvement >= PATIENCE:
                print("Early stopping: validation macro-F1 did not improve.")
                break

    (RESULTS_DIR / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    plt.figure(figsize=(8, 5)); plt.plot(history["train_loss"], label="Train"); plt.plot(history["val_loss"], label="Validation"); plt.xlabel("Epoch"); plt.ylabel("Cross-entropy loss"); plt.legend(); plt.tight_layout(); plt.savefig(RESULTS_DIR / "training_loss.png", dpi=300); plt.close()
    plt.figure(figsize=(8, 5)); plt.plot(history["train_accuracy"], label="Train accuracy"); plt.plot(history["val_accuracy"], label="Validation accuracy"); plt.plot(history["val_macro_f1"], label="Validation macro-F1"); plt.xlabel("Epoch"); plt.ylabel("Score"); plt.ylim(0, 1); plt.legend(); plt.tight_layout(); plt.savefig(RESULTS_DIR / "training_accuracy.png", dpi=300); plt.close()
    print(f"Finished. Best validation macro-F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
