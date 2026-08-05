"""Evaluate the selected checkpoint once on the untouched test set."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import BUSIDataset
from models.resnet18 import get_resnet18_cbam


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = Path("results")
EVAL_TRANSFORM = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["baseline", "weighted_loss", "cbam", "cbam_weighted"], default="cbam_weighted")
    parser.add_argument("--checkpoint", default="results/best_model_cbam.pth")
    args = parser.parse_args()
    split = json.loads(Path("splits.json").read_text(encoding="utf-8"))
    class_names = split["class_names"]
    dataset = BUSIDataset(split["dataset_root"], EVAL_TRANSFORM, split["test"])
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
    use_cbam = args.config in {"cbam", "cbam_weighted"}
    model = get_resnet18_cbam(use_cbam=use_cbam).to(DEVICE)
    model.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE, weights_only=True))
    model.eval()
    labels, predictions, probabilities = [], [], []
    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(DEVICE))
            labels.extend(targets.tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            probabilities.extend(torch.softmax(logits, dim=1).cpu().tolist())

    report_dict = classification_report(labels, predictions, target_names=class_names, output_dict=True, zero_division=0)
    report_text = classification_report(labels, predictions, target_names=class_names, zero_division=0)
    try:
        report_dict["macro_ovr_auc"] = roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")
    except ValueError:
        report_dict["macro_ovr_auc"] = None
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(report_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS_DIR / "classification_report.txt").write_text(report_text, encoding="utf-8")
    matrix = confusion_matrix(labels, predictions)
    display = ConfusionMatrixDisplay(matrix, display_labels=class_names)
    display.plot(cmap="Blues", values_format="d"); plt.title("ResNet18-CBAM test-set confusion matrix"); plt.tight_layout(); plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=300); plt.close()
    print(report_text)
    print(f"Macro one-vs-rest AUC: {report_dict['macro_ovr_auc']}")
    print(f"Saved test metrics for {args.config} to results/.")


if __name__ == "__main__":
    main()
