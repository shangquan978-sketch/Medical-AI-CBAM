"""Create a reproducible, stratified BUSI train/validation/test split."""

import json
from pathlib import Path

from sklearn.model_selection import train_test_split

SEED = 42
ROOT_DIR = "dataset"
OUTPUT_PATH = Path("splits.json")
CLASS_NAMES = ("normal", "benign", "malignant")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def discover_samples(root_dir):
    """Keep splitting independent from PyTorch so it can be audited anywhere."""
    samples = []
    root = Path(root_dir)
    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS or "_mask" in image_path.name:
                continue
            samples.append((str(image_path.relative_to(root)), label))
    return samples


def main():
    samples = discover_samples(ROOT_DIR)
    labels = [label for _, label in samples]

    train_samples, holdout_samples, train_labels, holdout_labels = train_test_split(
        samples, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    val_samples, test_samples = train_test_split(
        holdout_samples,
        test_size=0.50,
        stratify=holdout_labels,
        random_state=SEED,
    )

    split = {
        "seed": SEED,
        "dataset_root": ROOT_DIR,
        "class_names": list(CLASS_NAMES),
        "train": train_samples,
        "val": val_samples,
        "test": test_samples,
    }
    OUTPUT_PATH.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")

    for name, entries in (("train", train_samples), ("val", val_samples), ("test", test_samples)):
        counts = [sum(label == i for _, label in entries) for i in range(3)]
        print(f"{name:5}: {len(entries):3} images | normal={counts[0]}, benign={counts[1]}, malignant={counts[2]}")
    print(f"Saved reproducible split to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
