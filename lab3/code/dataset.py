"""Create a stratified CIFAR-10 split and load local datasets.

Run from lab3: python code/dataset.py
Split indices refer to the original ordering in torchvision's training dataset.
"""

import pickle
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SPLIT_PATH = DATA_DIR / "splits" / "seed42.npz"


def read_local_labels(data_dir=DATA_DIR):
    """Read the downloaded official batches without requiring PyTorch."""
    batch_dir = Path(data_dir) / "cifar-10-batches-py"
    training_labels = []
    for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
        with (batch_dir / name).open("rb") as source:
            batch = pickle.load(source, encoding="bytes")
        labels = np.asarray(batch[b"labels"], dtype=np.int64)
        if batch[b"data"].shape != (10000, 3072) or labels.shape != (10000,):
            raise ValueError(f"Unexpected CIFAR-10 batch shape: {name}")
        if name == "test_batch":
            test_labels = labels
        else:
            training_labels.append(labels)
    return np.concatenate(training_labels), test_labels


def validate_split(train_indices, val_indices, labels):
    """Check coverage, overlap and the requested per-class counts."""
    if train_indices.shape != (45000,) or val_indices.shape != (5000,):
        raise ValueError("Expected 45000 training and 5000 validation indices.")
    combined = np.concatenate([train_indices, val_indices])
    if not np.array_equal(np.sort(combined), np.arange(50000)):
        raise ValueError("Split indices must cover all training samples exactly once.")
    if not np.array_equal(np.bincount(labels[train_indices], minlength=10), [4500] * 10):
        raise ValueError("Each training class must contain 4500 samples.")
    if not np.array_equal(np.bincount(labels[val_indices], minlength=10), [500] * 10):
        raise ValueError("Each validation class must contain 500 samples.")


def prepare_split(data_dir=DATA_DIR):
    """Create or reuse seed42.npz and verify it against the local labels."""
    data_dir = Path(data_dir)
    split_path = data_dir / "splits" / "seed42.npz"
    labels, test_labels = read_local_labels(data_dir)
    if not np.array_equal(np.bincount(test_labels, minlength=10), [1000] * 10):
        raise ValueError("Expected 1000 official test samples per class.")
    if split_path.is_file():
        with np.load(split_path, allow_pickle=False) as saved:
            train_indices = saved["train_indices"]
            val_indices = saved["val_indices"]
    else:
        train_indices, val_indices = train_test_split(
            np.arange(len(labels)),
            test_size=5000,
            stratify=labels,
            random_state=42,
        )
        validate_split(train_indices, val_indices, labels)
        split_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(split_path, train_indices=train_indices, val_indices=val_indices)
    validate_split(train_indices, val_indices, labels)
    return train_indices, val_indices, labels, test_labels


def evaluation_transform(preprocessing="cifar10"):
    from torchvision import transforms
    from torchvision.models import ResNet18_Weights
    if preprocessing == "imagenet":
        return ResNet18_Weights.DEFAULT.transforms()
    if preprocessing != "cifar10":
        raise ValueError(f"Unknown preprocessing: {preprocessing}")
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])


def load_datasets(data_dir=DATA_DIR, preprocessing="cifar10"):
    """Return training, validation and test datasets with training augmentation.

    Requires torch and torchvision. Tensor values are normalized to [-1, 1].
    """
    from torch.utils.data import Subset
    from torchvision import datasets, transforms

    train_indices, val_indices, _, _ = prepare_split(data_dir)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    eval_transform = evaluation_transform(preprocessing)
    if preprocessing == "imagenet":
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            eval_transform,
        ])
    # Separate instances keep random augmentation exclusive to training samples.
    # Transforms run on access, so augmented images do not need to be saved.
    training = datasets.CIFAR10(
        root=str(data_dir), train=True, download=False, transform=train_transform,
    )
    validation = datasets.CIFAR10(
        root=str(data_dir), train=True, download=False, transform=eval_transform,
    )
    test = datasets.CIFAR10(
        root=str(data_dir), train=False, download=False, transform=eval_transform,
    )
    return (
        Subset(training, train_indices.tolist()),
        Subset(validation, val_indices.tolist()),
        test,
    )


def main():
    train_indices, val_indices, labels, test_labels = prepare_split()
    print("Split indices:", SPLIT_PATH)
    print("Train: 45000 | Validation: 5000 | Test: 10000")
    print("Class  Train  Validation  Test")
    for class_id in range(10):
        print(
            f"{class_id:5d}"
            f"{np.count_nonzero(labels[train_indices] == class_id):7d}"
            f"{np.count_nonzero(labels[val_indices] == class_id):12d}"
            f"{np.count_nonzero(test_labels == class_id):6d}"
        )
    print("Verified: no overlap and complete coverage of the official training set.")


if __name__ == "__main__":
    main()
