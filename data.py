"""Dataset loading with the normalization used in the source DM script."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.datasets.folder import default_loader


@dataclass(frozen=True)
class DatasetInfo:
    channel: int
    im_size: tuple
    num_classes: int
    mean: tuple
    std: tuple


DATASETS = {
    "MNIST": DatasetInfo(1, (28, 28), 10, (0.1307,), (0.3081,)),
    "FashionMNIST": DatasetInfo(1, (28, 28), 10, (0.2861,), (0.3530,)),
    "SVHN": DatasetInfo(3, (32, 32), 10,
                        (0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    "CIFAR10": DatasetInfo(3, (32, 32), 10,
                           (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "CIFAR100": DatasetInfo(3, (32, 32), 100,
                            (0.5071, 0.4866, 0.4409), (0.2673, 0.2564, 0.2762)),
    "TinyImageNet": DatasetInfo(3, (64, 64), 200,
                                (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


class TinyImageNetValidation(Dataset):
    """Read the official validation annotations using the training label map."""

    def __init__(self, root, class_to_idx, transform):
        root = Path(root)
        self.transform = transform
        self.samples = []
        annotations = root / "val" / "val_annotations.txt"
        for line in annotations.read_text(encoding="utf-8").splitlines():
            filename, wnid, *_ = line.split()
            self.samples.append((root / "val" / "images" / filename,
                                 class_to_idx[wnid]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return self.transform(default_loader(str(path))), label


def load_datasets(name, data_path):
    """Download torchvision datasets, or read an extracted TinyImageNet folder."""
    root = Path(data_path).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    info = DATASETS[name]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(info.mean, info.std),
    ])
    if name == "TinyImageNet":
        tiny_root = root / "tiny-imagenet-200"
        if not (tiny_root / "val" / "val_annotations.txt").is_file():
            raise FileNotFoundError(
                "Download and extract tiny-imagenet-200.zip into "
                f"{root}. Expected {tiny_root / 'val' / 'val_annotations.txt'}. "
                "See the dataset instructions in README.md."
            )
        train = datasets.ImageFolder(str(tiny_root / "train"), transform=transform)
        if len(train.classes) != info.num_classes:
            raise ValueError("TinyImageNet must contain all 200 training classes.")
        test = TinyImageNetValidation(tiny_root, train.class_to_idx, transform)
    elif name == "SVHN":
        train = datasets.SVHN(str(root), split="train", download=True, transform=transform)
        test = datasets.SVHN(str(root), split="test", download=True, transform=transform)
    else:
        dataset_class = getattr(datasets, name)
        train = dataset_class(str(root), train=True, download=True, transform=transform)
        test = dataset_class(str(root), train=False, download=True, transform=transform)
    return info, train, test


def cache_real_images(dataset, info, device):
    """Keep real images on the training device, as in the source implementation."""
    images = torch.empty((len(dataset), info.channel, *info.im_size),
                         dtype=torch.float32, device=device)
    labels = np.empty(len(dataset), dtype=np.int64)
    offset = 0
    for batch_images, batch_labels in DataLoader(dataset, batch_size=256, shuffle=False):
        end = offset + len(batch_labels)
        images[offset:end].copy_(batch_images.to(device))
        labels[offset:end] = batch_labels.numpy()
        offset = end
    class_indices = [np.flatnonzero(labels == c) for c in range(info.num_classes)]
    if any(len(indices) == 0 for indices in class_indices):
        raise ValueError("The training set has an empty class.")
    return images, class_indices
