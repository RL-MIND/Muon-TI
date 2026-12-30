"""Eight-task benchmark splits and class names in label order."""

from pathlib import Path

import torch
from torch.utils.data import random_split
from torchvision import datasets

from prompts import EUROSAT_CLASSES, GTSRB_CLASSES

EPOCHS = {
    "Cars": 35,
    "DTD": 76,
    "EuroSAT": 12,
    "GTSRB": 11,
    "MNIST": 5,
    "RESISC45": 15,
    "SUN397": 14,
    "SVHN": 4,
}


def get_dataset(root: Path, task: str, split: str, transform):
    """Return one split and the corresponding text labels for the CLIP head."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")

    # Only EuroSAT has a separate benchmark validation directory.
    if task == "EuroSAT":
        dataset = datasets.ImageFolder(root / "EuroSAT_splits" / split, transform)
        return dataset, [EUROSAT_CLASSES[name] for name in dataset.classes]

    source = "test" if split == "test" else "train"
    if task == "Cars":
        dataset = datasets.StanfordCars(root, split=source, transform=transform)
        classes = [name.replace("_", " ") for name in dataset.classes]
    elif task in ("DTD", "SUN397"):
        folder = "val" if source == "test" else "train"
        dataset = datasets.ImageFolder(root / task.lower() / folder, transform)
        # SUN397 uses a letter prefix, e.g. a_abbey.
        offset = 2 if task == "SUN397" else 0
        classes = [name[offset:].replace("_", " ") for name in dataset.classes]
    elif task == "GTSRB":
        dataset = datasets.GTSRB(root, split=source, transform=transform)
        classes = GTSRB_CLASSES
    elif task == "MNIST":
        dataset = datasets.MNIST(root, train=source == "train", transform=transform, download=True)
        classes = [str(i) for i in range(10)]
    elif task == "RESISC45":
        base = root / "resisc45"
        names = set((base / f"resisc45-{source}.txt").read_text().splitlines())
        dataset = datasets.ImageFolder(
            base / "NWPU-RESISC45",
            transform,
            is_valid_file=lambda path: Path(path).name in names,
        )
        classes = [name.replace("_", " ") for name in dataset.classes]
    elif task == "SVHN":
        dataset = datasets.SVHN(root / "svhn", split=source, transform=transform, download=True)
        classes = [str(i) for i in range(10)]
    else:
        raise ValueError(f"Unknown task: {task}")

    if split != "test":
        n_val = min(len(dataset) // 10, 5000)
        if not n_val:
            raise ValueError(f"Too few samples to split {task} into train and validation.")
        train, val = random_split(
            dataset, [len(dataset) - n_val, n_val], generator=torch.Generator().manual_seed(0)
        )
        dataset = train if split == "train" else val
    return dataset, classes
