"""Render ModelNet40 test inference from the best pretraining checkpoint.

The pass matches validation: one random rotation, no geometric augmentation,
dropout off. Pictures show the rotated cloud the network actually received.

    source smooth220_repro/env.sh
    python -m trfe.visualize_modelnet_infer
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from trfe.model import TRFENet
from trfe.pretrain_modelnet import augment, load_split

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "outputs" / "pretrain_modelnet" / "best.pt"
DATA = ROOT / "data" / "processed" / "modelnet40"
OUTPUT = ROOT / "outputs" / "pretrain_modelnet" / "infer_best"
SEED = 2025


def load_names(root: Path) -> list[str]:
    names = []
    for path in sorted((root / "test").glob("*.npz")):
        with np.load(path) as saved:
            names.extend(str(item) for item in saved["names"])
    return names


def predict(model: TRFENet, points: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predicted = []
    confidence = []
    batch_size = 8
    with torch.inference_mode():
        for start in range(0, len(points), batch_size):
            batch = torch.from_numpy(points[start:start + batch_size]).to(device)
            probability = torch.softmax(model.classify(batch), dim=1)
            confidence.append(probability.max(dim=1).values.cpu().numpy())
            predicted.append(probability.argmax(dim=1).cpu().numpy())
    return np.concatenate(predicted), np.concatenate(confidence)


def draw_cloud(axis, cloud: np.ndarray) -> None:
    xyz = cloud[:, :3]
    shown = xyz[::3]
    axis.scatter(shown[:, 0], shown[:, 1], shown[:, 2], c=shown[:, 2], s=2, cmap="viridis", linewidths=0, alpha=0.9)
    center = xyz.mean(axis=0)
    radius = max(float(np.quantile(np.linalg.norm(xyz - center, axis=1), 0.98)) + 0.05, 0.2)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_axis_off()
    axis.view_init(elev=18, azim=-58)


def sheet(path: Path, rows: list[dict], columns: int, title: str) -> None:
    count = len(rows)
    row_count = int(np.ceil(count / columns))
    figure = plt.figure(figsize=(columns * 3.1, row_count * 3.3 + 0.6), dpi=120)
    figure.suptitle(title, fontsize=14)
    for index, row in enumerate(rows):
        axis = figure.add_subplot(row_count, columns, index + 1, projection="3d")
        draw_cloud(axis, row["cloud"])
        correct = row["true"] == row["pred"]
        axis.set_title(
            f"{row['name']}\ntrue {row['true']}  pred {row['pred']}\n{row['confidence']:.0%}",
            fontsize=8,
            color="#166534" if correct else "#991b1b",
        )
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def accuracy_chart(path: Path, classes: list[str], labels: np.ndarray, predicted: np.ndarray) -> list[dict]:
    rows = []
    for index, name in enumerate(classes):
        chosen = labels == index
        support = int(chosen.sum())
        correct = int((predicted[chosen] == index).sum())
        rows.append({"class": name, "support": support, "correct": correct, "accuracy": correct / support})
    ordered = sorted(rows, key=lambda item: item["accuracy"])
    figure, axis = plt.subplots(figsize=(10, 9), dpi=140)
    color = ["#991b1b" if item["accuracy"] < 0.7 else "#1d4ed8" for item in ordered]
    axis.barh([item["class"] for item in ordered], [item["accuracy"] * 100 for item in ordered], color=color)
    axis.set_xlabel("Accuracy (%)")
    axis.set_ylabel("ModelNet40 class")
    axis.set_xlim(0, 100)
    axis.set_title("Best checkpoint on the official ModelNet40 test split")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return rows


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    classes = list(saved["classes"])
    points, labels, loaded_classes = load_split(DATA, "test", None)
    if loaded_classes != classes:
        raise SystemExit("Checkpoint class order does not match the test split.")
    names = load_names(DATA)
    np.random.seed(SEED)
    rotated = np.stack([augment(cloud, geometry=False) for cloud in points])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = saved["config"]
    model = TRFENet(len(classes), config["neighbors"], config["local_channels"], config["global_channels"]).to(device)
    model.encoder.load_state_dict(saved["encoder"])
    model.classifier.load_state_dict(saved["classifier"])
    predicted, confidence = predict(model, rotated, device)
    overall = float((predicted == labels).mean())
    per_class = accuracy_chart(OUTPUT / "per_class_accuracy.png", classes, labels, predicted)
    records = []
    for index, (true, pred, score, name) in enumerate(zip(labels, predicted, confidence, names)):
        records.append({
            "index": index,
            "name": name,
            "true": classes[int(true)],
            "pred": classes[int(pred)],
            "confidence": float(score),
            "correct": bool(true == pred),
        })
    correct = [row for row in records if row["correct"]]
    wrong = [row for row in records if not row["correct"]]
    correct.sort(key=lambda row: row["confidence"], reverse=True)
    wrong.sort(key=lambda row: row["confidence"], reverse=True)
    picked_correct = []
    seen = set()
    for row in correct:
        if row["true"] in seen:
            continue
        seen.add(row["true"])
        picked_correct.append({**row, "cloud": rotated[row["index"]]})
        if len(picked_correct) == 12:
            break
    picked_wrong = [{**row, "cloud": rotated[row["index"]]} for row in wrong[:12]]
    sheet(
        OUTPUT / "correct_examples.png",
        picked_correct,
        4,
        "Correct test shapes, one class each. The cloud is the rotated input.",
    )
    sheet(
        OUTPUT / "mistakes.png",
        picked_wrong,
        4,
        "Highest-confidence mistakes. The cloud is the rotated input.",
    )
    summary = {
        "checkpoint": str(CHECKPOINT),
        "epoch": int(saved["epoch"]),
        "recorded_validation_accuracy": saved.get("val", {}).get("accuracy"),
        "inference_accuracy": overall,
        "samples": int(len(labels)),
        "correct": int((predicted == labels).sum()),
        "seed": SEED,
        "protocol": "official ModelNet40 test split, one random rotation, no geometric augmentation, dropout off",
        "per_class": per_class,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"epoch {summary['epoch']} recorded {summary['recorded_validation_accuracy']:.4f} this pass {overall:.4f} device {device}")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
