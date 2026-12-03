"""Compare the pretrained and randomly initialized ResNet-18 experiments."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LAB_DIR = Path(__file__).resolve().parents[1]


def main():
    output = LAB_DIR / "result/comparison"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.5), layout="constrained")
    rows = []
    configs = []
    split_hashes = []
    correctness = []
    matrices = []
    for group, name, label in [("D", "resnet18_pretrained", "D 预训练"),
                                ("E", "resnet18_random", "E 随机初始化")]:
        directory = LAB_DIR / f"result/{name}_seed42"
        metrics = json.loads((directory / "metrics.json").read_text())
        metadata = json.loads((directory / "metadata.json").read_text())
        history = pd.read_csv(directory / "history.csv")
        classes = pd.read_csv(directory / "per_class.csv")
        predictions = pd.read_csv(directory / "predictions.csv")
        assert np.array_equal(predictions.sample_index, np.arange(10000))
        correctness.append((predictions.true_label == predictions.predicted_label).to_numpy())
        matrix = np.zeros((10, 10), dtype=int)
        np.add.at(matrix, (predictions.true_label, predictions.predicted_label), 1)
        matrices.append(matrix)
        assert matrix.sum() == metrics["test_total"] == 10000
        assert matrix.trace() == metrics["test_correct"]
        assert np.isclose(matrix.trace() / 10000, metrics["test_accuracy"])
        assert np.allclose(matrix.diagonal() / matrix.sum(axis=1), classes.accuracy)
        assert len(history) == metadata["config"]["epochs"]
        assert np.isclose(history.val_acc.max(), metrics["best_val_acc"])
        config = metadata["config"].copy()
        for key in ("pretrained", "result_dir", "checkpoint_dir"):
            config.pop(key)
        configs.append(config)
        split_hashes.append(metadata["split_sha256"])
        axes[0].plot(history.epoch, history.val_acc * 100, label=label)
        axes[1].plot(history.epoch, history.val_loss, label=label)
        axes[2].plot(classes.class_id, classes.accuracy * 100, marker="o", label=label)
        rows.append(dict(group=group, **metrics, parameters=metadata["parameters"],
                         training_minutes=metadata["training_seconds"] / 60,
                         peak_memory_mib=metadata["peak_memory_mib"],
                         split_sha256=metadata["split_sha256"]))
    assert configs[0] == configs[1]
    assert split_hashes[0] == split_hashes[1]
    d_correct, e_correct = correctness
    paired = {
        "random_errors_corrected_by_pretraining": int((d_correct & ~e_correct).sum()),
        "new_errors_with_pretraining": int((~d_correct & e_correct).sum()),
        "both_correct": int((d_correct & e_correct).sum()),
        "both_wrong": int((~d_correct & ~e_correct).sum()),
    }
    assert sum(paired.values()) == 10000
    (output / "transfer_paired.json").write_text(json.dumps(paired, indent=2) + "\n")
    axes[0].set(xlabel="轮次", ylabel="验证准确率 / %")
    axes[1].set(xlabel="轮次", ylabel="验证 loss")
    axes[2].set(ylabel="测试准确率 / %", xticks=range(10),
                xticklabels=["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"])
    for axis in axes:
        axis.legend(fontsize=9.5)
        axis.grid(alpha=0.2)
    fig.savefig(output / "transfer_comparison.png", dpi=220)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for axis, matrix, title in zip(axes, matrices, ["D 预训练", "E 随机初始化"]):
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1000)
        axis.set(title=title, xlabel="预测类别 ID", ylabel="真实类别 ID",
                 xticks=range(10), yticks=range(10))
        for row in range(10):
            for col in range(10):
                axis.text(col, row, str(matrix[row, col]), ha="center", va="center",
                          fontsize=8.5, color="white" if matrix[row, col] > 500 else "#172554")
    fig.savefig(output / "transfer_confusion.png", dpi=220)
    plt.close(fig)
    pd.DataFrame(rows).drop(columns="classes").to_csv(output / "transfer_summary.csv", index=False)
    print("Verified matched configurations, split hashes and test counts for D/E.")


if __name__ == "__main__":
    main()
