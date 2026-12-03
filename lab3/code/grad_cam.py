"""Compare true-class Grad-CAM maps for A and the validation-selected model."""

import argparse
import json
import csv
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
REPORT_CASES = [(245, "corrected"), (78, "persistent"), (224, "new"), (312, "new")]


def read_predictions(name, targets):
    with (LAB_DIR / "result" / name / "predictions.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if [int(row["sample_index"]) for row in rows] != list(range(len(targets))):
        raise ValueError(f"Unexpected test sample ordering for {name}.")
    if not np.array_equal([int(row["true_label"]) for row in rows], targets):
        raise ValueError(f"Test labels disagree with the local dataset for {name}.")
    return np.asarray([int(row["predicted_label"]) for row in rows])


def heatmap(model, image, target):
    import torch.nn.functional as functional
    model.zero_grad(set_to_none=True)
    features = model.features(image)
    features.retain_grad()
    logits = model.classifier(features)
    logits[0, target].backward()
    weights = features.grad.mean(dim=(2, 3), keepdim=True)
    cam = (features * weights).sum(dim=1, keepdim=True).relu()
    cam = functional.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)[0,0]
    cam = cam / cam.max().clamp(min=1e-12)
    return cam.detach().cpu().numpy(), int(logits.argmax(dim=1).item())


def main(report_cases=False):
    import torch
    from torchvision import transforms
    from PIL import Image
    from models import create_model

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    output = LAB_DIR / "result/comparison"
    selection = (
        {"experiment": "baseline_cosine_seed42", "best_group": "B"}
        if report_cases else json.loads((output / "selection.json").read_text())
    )
    prefix = "error_case" if report_cases else "grad_cam"
    names = ["baseline_seed42", selection["experiment"]]
    with (LAB_DIR / "data/cifar-10-batches-py/test_batch").open("rb") as source:
        batch = pickle.load(source, encoding="bytes")
    images = batch[b"data"].reshape(-1,3,32,32).transpose(0,2,3,1)
    targets = np.asarray(batch[b"labels"])
    predictions = []
    models = []
    for name in names:
        predictions.append(read_predictions(name, targets))
        checkpoint = torch.load(LAB_DIR / "checkpoints" / name / "best.pt", map_location="cpu", weights_only=True)
        model = create_model(checkpoint["config"]["model"]).cuda().eval()
        model.load_state_dict(checkpoint["model_state_dict"])
        models.append(model)
    indices = []
    for target in [3,5]:
        candidates = np.flatnonzero((targets == target) & (predictions[0] != target))
        ordered = sorted(candidates.tolist(), key=lambda index: (predictions[1][index] != target, index))
        indices.extend(ordered[:2])
    if report_cases:
        indices = [index for index, _ in REPORT_CASES]
        c_predictions = read_predictions("residual_cosine_seed42", targets)
        for index, status in REPORT_CASES:
            a_correct = predictions[0][index] == targets[index]
            b_correct = predictions[1][index] == targets[index]
            actual = {
                (False, True): "corrected", (False, False): "persistent",
                (True, False): "new", (True, True): "both_correct",
            }[(bool(a_correct), bool(b_correct))]
            if actual != status:
                raise ValueError(f"Report sample {index} is {actual}, expected {status}.")
    classes = json.loads((LAB_DIR / "result/baseline_seed42/metrics.json").read_text())["classes"]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,)*3,(0.5,)*3)])
    maps = np.zeros((2, len(indices), 32, 32), dtype=np.float32)
    predicted_labels = np.zeros((2, len(indices)), dtype=np.int64)
    details = []
    for col, index in enumerate(indices):
        image = images[index]
        target = int(targets[index])
        item = {"sample_index": index, "target_class": target, "predictions": {}}
        for row, (name, model) in enumerate(zip(names, models), 1):
            cam, prediction = heatmap(model, transform(Image.fromarray(image)).unsqueeze(0).cuda(), target)
            if prediction != int(predictions[row - 1][index]):
                raise RuntimeError(f"Grad-CAM prediction disagrees with saved evaluation for sample {index}.")
            maps[row-1,col] = cam
            predicted_labels[row-1,col] = prediction
            group = "A" if row == 1 else selection["best_group"]
            item["predictions"][group] = prediction
        details.append(item)
        if report_cases:
            details[-1] = {
                "sample_index": index, "status": REPORT_CASES[col][1], "true_label": target,
                "A_prediction": int(predicted_labels[0, col]),
                "B_prediction": int(predicted_labels[1, col]),
                "C_prediction": int(c_predictions[index]),
            }
    np.savez(output / f"{prefix}_arrays.npz", images=images[indices], maps=maps,
             predictions=predicted_labels, targets=targets[indices], indices=np.asarray(indices),
             classes=np.asarray(classes), groups=np.asarray(["A", selection["best_group"]]))
    (output / f"{prefix}_samples.json").write_text(json.dumps({
        "selection": "fixed report figure 8 cases: one corrected, one persistent and two new errors" if report_cases else "two A errors for cat and dog, prioritizing errors corrected by the validation-selected model",
        "target": "true class", "feature_resolution": [4,4], "samples": details,
    }, indent=2) + "\n")
    print("Grad-CAM samples:", indices)
    # Keep PyTorch's and plotting libraries' OpenMP runtimes in separate processes.
    command = [sys.executable, str(Path(__file__).resolve()), "--render"]
    if report_cases:
        command.append("--report-cases")
    subprocess.run(command, check=True)


def render(report_cases=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})

    output = LAB_DIR / "result/comparison"
    prefix = "error_case" if report_cases else "grad_cam"
    with np.load(output / f"{prefix}_arrays.npz", allow_pickle=False) as arrays:
        images, maps = arrays["images"], arrays["maps"]
        predictions, targets = arrays["predictions"], arrays["targets"]
        indices, classes, groups = arrays["indices"], arrays["classes"], arrays["groups"]
    if report_cases and indices.tolist() != [index for index, _ in REPORT_CASES]:
        raise ValueError("Cached report samples disagree with the fixed figure 8 order.")
    classes = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
    fig, axes = plt.subplots(3, len(indices), figsize=(9, 5.8), layout="constrained", squeeze=False)
    for col, index in enumerate(indices):
        axes[0,col].imshow(images[col], interpolation="nearest")
        title = f"#{index}｜真实类别：{classes[targets[col]]}"
        if report_cases:
            status = {"corrected": "纠正旧错例", "persistent": "持续误分", "new": "新增误分"}[REPORT_CASES[col][1]]
            title = f"{status} #{index}\n真实类别：{classes[targets[col]]}"
        axes[0,col].set_title(title, fontsize=10)
        for row in range(2):
            axes[row+1,col].imshow(images[col])
            axes[row+1,col].imshow(maps[row,col], cmap="jet", vmin=0, vmax=1, alpha=0.45)
            axes[row+1,col].set_title(f"{groups[row]} 组预测：{classes[predictions[row,col]]}", fontsize=10)
    for axis in axes.flat:
        axis.axis("off")
    fig.suptitle("真实类别 Grad-CAM｜纠正、持续误分与新增误分" if report_cases else "真实类别 Grad-CAM｜原图 / A 组 / 验证集选定模型", fontsize=11)
    fig.savefig(output / f"{prefix}_comparison.png", dpi=180)
    plt.close(fig)
    print("Rendered Grad-CAM comparison.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-cases", action="store_true", help="Generate report figure 8 for fixed A/B error cases.")
    parser.add_argument("--render", action="store_true", help="Render cached Grad-CAM arrays without loading models.")
    args = parser.parse_args()
    if args.render:
        render(args.report_cases)
    else:
        main(args.report_cases)
