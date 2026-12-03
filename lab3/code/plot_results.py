"""Plot a configured experiment's saved results and local CIFAR-10 images."""

import argparse
import json
from pathlib import Path
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

LAB_DIR = Path(__file__).resolve().parents[1]


def plot_results(config):
    result_dir = LAB_DIR / config["result_dir"]
    figures = result_dir / "figures"
    history = pd.read_csv(result_dir / "history.csv")
    predictions = pd.read_csv(result_dir / "predictions.csv")
    per_class = pd.read_csv(result_dir / "per_class.csv")
    metrics = json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))
    classes = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
    targets = predictions.true_label.to_numpy(dtype=int)
    predicted = predictions.predicted_label.to_numpy(dtype=int)
    if not np.array_equal(predictions.sample_index.to_numpy(), np.arange(10000)):
        raise ValueError("Expected predictions for all 10000 test samples in original order.")
    matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(matrix, (targets, predicted), 1)
    assert matrix.sum() == metrics["test_total"] == 10000
    assert np.trace(matrix) == metrics["test_correct"]
    assert np.isclose(np.trace(matrix) / matrix.sum(), metrics["test_accuracy"])
    assert np.array_equal(per_class.class_id, np.arange(10))
    assert np.array_equal(matrix.sum(axis=1), per_class.total)
    assert np.array_equal(matrix.diagonal(), per_class.correct)
    assert np.allclose(matrix.diagonal() / matrix.sum(axis=1), per_class.accuracy)
    assert np.isclose(history.val_acc.max(), metrics["best_val_acc"])
    best = history.loc[history.epoch == metrics["best_epoch"]]
    assert len(best) == 1 and np.isclose(best.val_acc.iloc[0], metrics["best_val_acc"])
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for axis, metric, label in zip(axes, ["loss", "acc"], ["交叉熵 loss", "准确率"]):
        axis.plot(history.epoch, history[f"train_{metric}"], label="训练集", color="#2563eb")
        axis.plot(history.epoch, history[f"val_{metric}"], label="验证集", color="#ea580c")
        axis.axvline(metrics["best_epoch"], color="#475569", linestyle="--", label=f"最佳轮次（{metrics['best_epoch']}）")
        axis.set(xlabel="轮次", ylabel=label, title=f"训练与验证{' loss' if metric == 'loss' else '准确率'}")
        axis.grid(alpha=0.2)
        axis.legend()
    axes[1].set_ylim(0, 1)
    fig.savefig(figures / "learning_curves.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 9), layout="constrained")
    heatmap = axis.imshow(matrix, cmap="Blues", vmin=0)
    fig.colorbar(heatmap, ax=axis, label="样本数", shrink=0.85)
    axis.set(xticks=range(10), yticks=range(10), xticklabels=classes, yticklabels=classes,
             xlabel="预测类别", ylabel="真实类别",
             title=f"CIFAR-10 测试集混淆矩阵｜准确率 {metrics['test_accuracy']:.2%}")
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
    for row in range(10):
        for col in range(10):
            axis.text(col, row, str(matrix[row, col]), ha="center", va="center",
                      color="white" if matrix[row, col] > matrix.max() / 2 else "#172554", fontsize=9)
    fig.savefig(figures / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    # Select examples from the four most frequent directed confusion pairs.
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    pairs = np.argsort(-errors.ravel(), kind="stable")
    selected = []
    for pair in pairs:
        true_class, predicted_class = divmod(int(pair), 10)
        if errors[true_class, predicted_class] == 0 or len(selected) == 4:
            break
        indices = np.flatnonzero((targets == true_class) & (predicted == predicted_class))[:4]
        selected.append((true_class, predicted_class, indices))
    test_path = LAB_DIR / config.get("data_dir", "data") / "cifar-10-batches-py/test_batch"
    with test_path.open("rb") as source:
        test_batch = pickle.load(source, encoding="bytes")
    assert np.array_equal(test_batch[b"labels"], targets)
    test_images = test_batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    fig, axes = plt.subplots(max(1, len(selected)), 4, figsize=(12, max(3, 2.8 * len(selected))),
                             squeeze=False, layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    if not selected:
        axes[0, 0].text(0.5, 0.5, "测试集无误分类样本", ha="center")
    for row, (true_class, predicted_class, indices) in enumerate(selected):
        for col, index in enumerate(indices):
            axes[row, col].imshow(test_images[index], interpolation="nearest")
            axes[row, col].set_title(
                f"样本 {index}\n真实类别：{classes[true_class]}\n预测类别：{classes[predicted_class]}", fontsize=10)
    fig.suptitle("常见混淆类别中的误分类样本", fontsize=14)
    fig.savefig(figures / "misclassified.png", dpi=180)
    plt.close(fig)
    print("Saved three figures. Verified confusion matrix totals, per-class metrics and overall accuracy.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=LAB_DIR / "configs/baseline.yaml")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    plot_results(config)


if __name__ == "__main__":
    main()
