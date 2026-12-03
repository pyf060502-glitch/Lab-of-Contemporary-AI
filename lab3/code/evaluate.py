"""Evaluate a configured CNN's best checkpoint on the CIFAR-10 test set."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
import yaml

from models import create_model
from dataset import evaluation_transform

LAB_DIR = Path(__file__).resolve().parents[1]


def evaluate(config):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    result_dir = LAB_DIR / config["result_dir"]
    checkpoint_path = LAB_DIR / config["checkpoint_dir"] / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    device = torch.device(config.get("device", "cuda"))
    if config.get("model", "baseline") != checkpoint["config"].get("model", "baseline"):
        raise ValueError("Configured model does not match the checkpoint.")
    transform = evaluation_transform(config.get("preprocessing", "cifar10"))
    test = datasets.CIFAR10(
        root=str(LAB_DIR / config.get("data_dir", "data")),
        train=False, download=False, transform=transform,
    )
    loader = DataLoader(test, batch_size=config["batch_size"], shuffle=False,
                        num_workers=config.get("num_workers", 0))
    model = create_model(config.get("model", "baseline")).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    predictions = []
    with torch.no_grad():
        for images, _ in loader:
            predictions.extend(model(images.to(device)).argmax(dim=1).tolist())
    targets = np.asarray(test.targets)
    predictions = np.asarray(predictions)
    matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(matrix, (targets, predictions), 1)
    assert int(matrix.sum()) == len(test) == 10000
    correct = int(np.trace(matrix))
    metrics = {
        "best_epoch": checkpoint["best_epoch"],
        "best_val_acc": checkpoint["best_val_acc"],
        "test_correct": correct,
        "test_total": len(test),
        "test_accuracy": correct / len(test),
        "classes": test.classes,
        "model": config.get("model", "baseline"),
        "device": str(device),
    }
    result_dir.mkdir(parents=True, exist_ok=True)
    with (result_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["sample_index", "true_label", "predicted_label", "true_class", "predicted_class"])
        for index, (target, prediction) in enumerate(zip(targets, predictions)):
            writer.writerow([index, int(target), int(prediction), test.classes[target], test.classes[prediction]])
    with (result_dir / "per_class.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["class_id", "class_name", "total", "correct", "accuracy"])
        for class_id, name in enumerate(test.classes):
            total = int(matrix[class_id].sum())
            class_correct = int(matrix[class_id, class_id])
            writer.writerow([class_id, name, total, class_correct, class_correct / total])
    (result_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=LAB_DIR / "configs/baseline.yaml")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    torch.set_num_threads(4)
    evaluate(config)


if __name__ == "__main__":
    main()
