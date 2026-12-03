"""Train a configured CNN using the fixed CIFAR-10 training/validation split.

From lab3: python code/train.py --config configs/baseline.yaml
Relative paths in the configuration are resolved from the lab3 directory.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from dataset import load_datasets
from models import create_model


LAB_DIR = Path(__file__).resolve().parents[1]


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Return sample-weighted mean loss and accuracy as a fraction."""
    training = optimizer is not None
    if training:
        model.train()
    else:
        model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Encountered non-finite loss.")
            if training:
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += batch_size
    if total == 0:
        raise ValueError("Cannot run an epoch on an empty dataset.")
    return total_loss / total, correct / total


def train(config, resume=False, pause_after=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    if config["optimizer"] != "AdamW":
        raise ValueError("This baseline expects optimizer: AdamW.")
    if config["epochs"] < 1 or config["batch_size"] < 1:
        raise ValueError("epochs and batch_size must be positive.")

    requested_device = config.get("device", "auto")
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if requested_device == "auto" else torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this experiment but is unavailable.")
    data_dir = LAB_DIR / config.get("data_dir", "data")
    result_dir = LAB_DIR / config["result_dir"]
    checkpoint_dir = LAB_DIR / config["checkpoint_dir"]
    history_path = result_dir / "history.csv"
    checkpoint_path = checkpoint_dir / "best.pt"
    last_path = checkpoint_dir / "last.pt"
    if pause_after is not None and not 1 <= pause_after <= config["epochs"]:
        raise ValueError("pause_after must be within the configured training budget.")
    if not resume and (history_path.exists() or checkpoint_path.exists()):
        raise FileExistsError("Experiment outputs already exist. Choose new output directories.")
    training, validation, _ = load_datasets(data_dir, config.get("preprocessing", "cifar10"))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        training, batch_size=config["batch_size"], shuffle=True,
        num_workers=config.get("num_workers", 0), generator=generator,
    )
    val_loader = DataLoader(
        validation, batch_size=config["batch_size"], shuffle=False,
        num_workers=config.get("num_workers", 0),
    )
    model = create_model(config.get("model", "baseline"), config.get("pretrained", False)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler_name = config.get("scheduler", "none")
    if scheduler_name not in ("none", "cosine"):
        raise ValueError(f"Unknown scheduler: {scheduler_name}")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=config.get("eta_min", 1e-6),
    ) if scheduler_name == "cosine" else None
    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    best_epoch = 0
    start_epoch = 1
    prior_seconds = 0.0
    prior_peak = 0.0
    fields = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "learning_rate", "epoch_seconds"]
    if resume:
        saved = torch.load(last_path if last_path.exists() else checkpoint_path,
                           map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Resume configuration differs from the saved configuration.")
        completed = saved.get("epoch", saved["best_epoch"])
        if pause_after is not None and pause_after <= completed:
            raise ValueError("Requested pause epoch has already been completed.")
        with history_path.open(newline="", encoding="utf-8") as source:
            history = list(csv.DictReader(source))
        history = [row for row in history if int(row["epoch"]) <= completed]
        if [int(row["epoch"]) for row in history] != list(range(1, completed + 1)):
            raise ValueError("History does not cover the checkpoint epochs.")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(saved["scheduler_state_dict"])
        best_epoch, best_val_acc = saved["best_epoch"], saved["best_val_acc"]
        start_epoch = completed + 1
        prior_seconds = saved.get("training_seconds", sum(float(row["epoch_seconds"]) for row in history))
        prior_peak = saved.get("peak_memory_mib", 0.0)
        if "rng" in saved:
            rng = saved["rng"]
            random.setstate(rng["python"])
            np.random.set_state((rng["numpy"][0], np.asarray(rng["numpy"][1], dtype=np.uint32),
                                 *rng["numpy"][2:]))
            torch.set_rng_state(rng["torch"])
            generator.set_state(rng["loader"])
            if device.type == "cuda":
                torch.cuda.set_rng_state_all(rng["cuda"])
        else:
            # Legacy ResNet-18 has no stochastic layers. Replaying the original
            # crop/flip and loader draws restores its RNG without model updates.
            if config.get("model") != "resnet18" or config.get("num_workers", 0) != 0:
                raise ValueError("Legacy RNG recovery requires ResNet-18 and num_workers=0.")
            from torchvision import transforms
            original_train = training.dataset.transform
            original_val = validation.dataset.transform
            training.dataset.transform = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(p=0.5), transforms.ToTensor(),
            ])
            validation.dataset.transform = transforms.ToTensor()
            try:
                for epoch in range(1, completed + 1):
                    for _ in train_loader:
                        pass
                    for _ in val_loader:
                        pass
                    print(f"Restored data RNG through epoch {epoch}/{completed}", flush=True)
            finally:
                training.dataset.transform = original_train
                validation.dataset.transform = original_val
        temporary_history = history_path.with_suffix(".csv.tmp")
        with temporary_history.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(history)
        temporary_history.replace(history_path)
    (result_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    print(f"Device: {device} | Train: {len(training)} | Validation: {len(validation)}", flush=True)
    with history_path.open("a" if resume else "x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        if not resume:
            writer.writeheader()
        output.flush()
        for epoch in range(start_epoch, config["epochs"] + 1):
            epoch_started = time.perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
            if scheduler is not None:
                scheduler.step()
            if val_acc > best_val_acc:
                best_val_acc, best_epoch = val_acc, epoch
                temporary = checkpoint_path.with_suffix(".pt.tmp")
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val_acc": best_val_acc,
                    "config": config,
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                }, temporary)
                temporary.replace(checkpoint_path)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds = time.perf_counter() - epoch_started
            writer.writerow(dict(zip(fields, [epoch, train_loss, val_loss, train_acc, val_acc, learning_rate, seconds])))
            output.flush()
            numpy_state = np.random.get_state()
            temporary_last = last_path.with_suffix(".pt.tmp")
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                "best_epoch": best_epoch, "best_val_acc": best_val_acc,
                "config": config,
                "training_seconds": prior_seconds + time.perf_counter() - started,
                "peak_memory_mib": max(prior_peak, torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0,
                "rng": {
                    "python": random.getstate(),
                    "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
                    "torch": torch.get_rng_state(), "loader": generator.get_state(),
                    "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                },
            }, temporary_last)
            temporary_last.replace(last_path)
            print(
                f"Epoch {epoch:02d}/{config['epochs']} | "
                f"train loss={train_loss:.4f}, acc={train_acc:.4f} | "
                f"val loss={val_loss:.4f}, acc={val_acc:.4f} | best epoch={best_epoch}",
                flush=True,
            )
            if pause_after == epoch and epoch < config["epochs"]:
                print(f"Paused after epoch {epoch}. Resume checkpoint: {last_path}", flush=True)
                return
    import torchvision
    metadata = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": sys.version.split()[0],
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "precision": "float32", "tf32": False,
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_seconds": prior_seconds + time.perf_counter() - started,
        "peak_memory_mib": max(prior_peak, torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0,
        "split_sha256": hashlib.sha256((data_dir / "splits/seed42.npz").read_bytes()).hexdigest(),
        "config": config,
    }
    (result_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}", flush=True)
    print(f"Best checkpoint: {checkpoint_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=LAB_DIR / "configs" / "baseline.yaml")
    parser.add_argument("--resume", action="store_true", help="Continue from the latest saved epoch.")
    parser.add_argument("--pause-after", type=int, help="Save and pause after this epoch.")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    train(config, resume=args.resume, pause_after=args.pause_after)


if __name__ == "__main__":
    main()
