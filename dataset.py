"""Dataset utilities for BUSI breast-ultrasound classification."""

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


CLASS_NAMES = ("normal", "benign", "malignant")
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


class BUSIDataset(Dataset):
    """BUSI images with masks excluded.

    ``samples`` lets train/validation/test datasets share the same file split
    while using different transforms. Each sample is ``(relative_path, label)``.
    """

    def __init__(self, root_dir="dataset", transform=None, samples=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = samples if samples is not None else self._discover_samples()

    def _discover_samples(self):
        samples = []
        for class_name, label in CLASS_TO_IDX.items():
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Missing class directory: {class_dir}")
            for image_path in sorted(class_dir.iterdir()):
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS or "_mask" in image_path.name:
                    continue
                samples.append((str(image_path.relative_to(self.root_dir)), label))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        relative_path, label = self.samples[index]
        image = Image.open(self.root_dir / relative_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label
