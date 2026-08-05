"""Train the selected configuration on all development data before one final test."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import BUSIDataset
from models.resnet18 import get_resnet18_cbam


CONFIGS = {
    "baseline": {"use_cbam": False, "weighted_loss": False},
    "weighted_loss": {"use_cbam": False, "weighted_loss": True},
    "cbam": {"use_cbam": True, "weighted_loss": False},
    "cbam_weighted": {"use_cbam": True, "weighted_loss": True},
}
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10), transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def suggested_epochs(config):
    summary = Path("experiments") / "cross_validation" / config / "summary.json"
    if not summary.exists():
        raise FileNotFoundError("Run cross_validate.py for this configuration before final training, or pass --epochs.")
    return max(1, round(json.loads(summary.read_text(encoding="utf-8"))["best_epoch_mean"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=CONFIGS, default="cbam_weighted")
    parser.add_argument("--epochs", type=int, default=None, help="Defaults to mean best epoch from cross-validation.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)
    epochs = args.epochs or suggested_epochs(args.config)
    split = json.loads(Path("splits.json").read_text(encoding="utf-8"))
    dev_samples = split["train"] + split["val"]
    dataset = BUSIDataset(split["dataset_root"], TRAIN_TRANSFORM, dev_samples)
    loader = DataLoader(dataset, args.batch_size, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = CONFIGS[args.config]
    model = get_resnet18_cbam(use_cbam=config["use_cbam"]).to(device)
    if config["weighted_loss"]:
        counts = np.bincount([label for _, label in dev_samples], minlength=3)
        weights = torch.tensor(len(dev_samples) / (3 * counts), dtype=torch.float32, device=device)
    else:
        weights = None
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    history = []
    for epoch in range(1, epochs + 1):
        model.train(); loss_sum = 0.0; correct = 0
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(); logits = model(images); loss = criterion(logits, targets)
            loss.backward(); optimizer.step()
            loss_sum += loss.item() * targets.size(0); correct += (logits.argmax(1) == targets).sum().item()
        row = {"epoch": epoch, "loss": loss_sum / len(dataset), "accuracy": correct / len(dataset)}
        history.append(row); print(f"Epoch {epoch:02d}/{epochs}: loss={row['loss']:.4f}, accuracy={row['accuracy']:.4f}")
    Path("results").mkdir(exist_ok=True)
    checkpoint = Path("results") / f"final_{args.config}.pth"
    torch.save(model.state_dict(), checkpoint)
    with (Path("results") / f"final_{args.config}_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "loss", "accuracy"]); writer.writeheader(); writer.writerows(history)
    print(f"Saved final model to {checkpoint}. Run: python test.py --config {args.config} --checkpoint {checkpoint}")


if __name__ == "__main__":
    main()
