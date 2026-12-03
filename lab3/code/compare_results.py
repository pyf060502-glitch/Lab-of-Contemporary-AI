"""Compare the completed A/B/C experiments using saved results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAB_DIR = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "A": "baseline_seed42",
    "B": "baseline_cosine_seed42",
    "C": "residual_cosine_seed42",
}
LABELS = {"A": "A：基础 CNN / 固定学习率", "B": "B：基础 CNN / 余弦退火", "C": "C：残差 CNN / 余弦退火"}
COLORS = {"A": "#2563eb", "B": "#d97706", "C": "#059669"}


def main():
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})
    output = LAB_DIR / "result/comparison"
    output.mkdir(parents=True, exist_ok=True)
    records, histories, matrices, per_classes = [], {}, {}, {}
    split_hashes = set()
    for group, name in EXPERIMENTS.items():
        directory = LAB_DIR / "result" / name
        metrics = json.loads((directory / "metrics.json").read_text())
        metadata = json.loads((directory / "metadata.json").read_text())
        history = pd.read_csv(directory / "history.csv")
        predictions = pd.read_csv(directory / "predictions.csv")
        per_class = pd.read_csv(directory / "per_class.csv")
        assert len(history) == 30 and np.array_equal(history.epoch, np.arange(1, 31))
        assert np.array_equal(predictions.sample_index, np.arange(10000))
        assert metadata["device"] == "cuda" and metrics["device"] == "cuda"
        split_hashes.add(metadata["split_sha256"])
        matrix = np.zeros((10, 10), dtype=int)
        np.add.at(matrix, (predictions.true_label.to_numpy(), predictions.predicted_label.to_numpy()), 1)
        assert matrix.sum() == 10000 and np.trace(matrix) == metrics["test_correct"]
        assert np.allclose(matrix.diagonal() / matrix.sum(1), per_class.accuracy)
        records.append({
            "group": group, "experiment": name,
            "model": metadata["config"]["model"], "scheduler": metadata["config"]["scheduler"],
            "best_epoch": metrics["best_epoch"], "best_val_acc": metrics["best_val_acc"],
            "test_accuracy": metrics["test_accuracy"], "test_correct": metrics["test_correct"],
            "parameters": metadata["parameters"], "training_seconds": metadata["training_seconds"],
            "peak_memory_mib": metadata["peak_memory_mib"], "gpu": metadata["gpu"],
            "cat_to_dog": int(matrix[3, 5]), "dog_to_cat": int(matrix[5, 3]),
        })
        histories[group], matrices[group], per_classes[group] = history, matrix, per_class
    assert len(split_hashes) == 1
    summary = pd.DataFrame(records)
    summary.to_csv(output / "summary.csv", index=False)
    best = max(records, key=lambda row: row["best_val_acc"])["group"]
    (output / "selection.json").write_text(json.dumps({
        "criterion": "highest validation accuracy; ties retain A/B/C order",
        "best_group": best, "experiment": EXPERIMENTS[best],
    }, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for group, history in histories.items():
        for axis, column in zip(axes, ["val_acc", "val_loss", "learning_rate"]):
            axis.plot(history.epoch, history[column], label=LABELS[group], color=COLORS[group])
    for axis, label in zip(axes, ["验证准确率", "验证 loss", "学习率"]):
        axis.set(xlabel="轮次", ylabel=label)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    axes[2].set_yscale("log")
    fig.savefig(output / "learning_curves.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    positions = np.arange(3)
    axes[0].bar(positions - 0.18, summary.best_val_acc * 100, 0.36, label="验证集")
    axes[0].bar(positions + 0.18, summary.test_accuracy * 100, 0.36, label="测试集")
    axes[0].set(xticks=positions, xticklabels=list(EXPERIMENTS), ylim=(0, 100), ylabel="准确率（%）")
    axes[0].legend()
    bars = axes[1].bar(list(EXPERIMENTS), summary.training_seconds / 60, color=list(COLORS.values()))
    axes[1].bar_label(bars, fmt="%.2f")
    axes[1].set(ylabel="30 轮训练耗时（分钟）")
    fig.savefig(output / "accuracy_comparison.png", dpi=180)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(11, 4), layout="constrained")
    for i, group in enumerate(EXPERIMENTS):
        axis.bar(np.arange(10) + (i - 1) * 0.25, per_classes[group].accuracy * 100, 0.25,
                 label=LABELS[group], color=COLORS[group])
    axis.set(xticks=range(10), xticklabels=["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"], ylim=(0,100), ylabel="每类准确率（%）")
    axis.tick_params(axis="x", rotation=30)
    axis.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3)
    fig.savefig(output / "per_class_comparison.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    maximum = max(matrices["A"].max(), matrices[best].max())
    for axis, group in zip(axes, ["A", best]):
        axis.imshow(matrices[group], cmap="Blues", vmin=0, vmax=maximum)
        axis.set(title=LABELS[group], xlabel="预测类别 ID", ylabel="真实类别 ID",
                 xticks=range(10), yticks=range(10))
        for row in range(10):
            for col in range(10):
                axis.text(col, row, str(matrices[group][row,col]), ha="center", va="center", fontsize=8.5,
                          color="white" if matrices[group][row,col] > maximum / 2 else "#172554")
    fig.savefig(output / "confusion_comparison.png", dpi=180)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(4.6, 4.3), layout="constrained")
    matrix = matrices["A"]
    axis.imshow(matrix, cmap="Blues", vmin=0)
    axis.set(title=LABELS["A"], xlabel="预测类别 ID", ylabel="真实类别 ID",
             xticks=range(10), yticks=range(10))
    axis.tick_params(labelsize=9)
    for row in range(10):
        for col in range(10):
            axis.text(col, row, str(matrix[row,col]), ha="center", va="center", fontsize=9,
                      color="white" if matrix[row,col] > matrix.max()/2 else "#172554")
    fig.savefig(output / "baseline_confusion_report.png", dpi=220)
    plt.close(fig)
    print(summary.to_string(index=False))
    print("Validation-selected group:", best)


if __name__ == "__main__":
    main()
