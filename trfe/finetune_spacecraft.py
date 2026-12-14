"""Fine-tune TRFE on the labeled spacecraft clouds.

Load the ModelNet encoder, discard its 40-way head, and train a shape classifier
plus one direction regressor per shape class. Rotations and the 2048-point draw
are online. Panel articulation is omitted until a panel mask exists.

Do not start the 100-epoch run while ModelNet pretraining still occupies the GPU.

    source smooth220_repro/env.sh
    python -m trfe.finetune_spacecraft --resume trfe/outputs/finetune_spacecraft/last.pt
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from trfe.model import ClassificationHead, DirectionRegressor, Encoder, symmetry_regression_loss, vector_angle_loss
from trfe.pretrain_modelnet import random_rotation

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
ANNOTATIONS = ROOT / "data" / "annotations" / "axes.json"
DEFAULT_INIT = ROOT / "outputs" / "pretrain_modelnet" / "best.pt"
DEFAULT_OUTPUT = ROOT / "outputs" / "finetune_spacecraft"
POINT_COUNT = 2048


class SpacecraftTRFE(nn.Module):
    def __init__(self, shape_classes: list[str], neighbors: int, local_channels: int, global_channels: int):
        super().__init__()
        self.shape_classes = list(shape_classes)
        self.encoder = Encoder(neighbors, local_channels, global_channels)
        self.classifier = ClassificationHead(global_channels, len(shape_classes))
        self.regressors = nn.ModuleDict({name: DirectionRegressor(global_channels) for name in shape_classes})


def load_records(split: str) -> tuple[list[dict], list[str]]:
    document = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    records = [record for record in document["models"] if record.get("split") == split]
    if any(not record.get("reviewed") for record in records):
        raise SystemExit(f"{split} contains a model that is not reviewed")
    classes = sorted({record["shape_class"] for record in document["models"] if record.get("reviewed")})
    if not classes:
        raise SystemExit("No reviewed shape classes")
    for name in classes:
        if not name.isidentifier():
            raise SystemExit(f"Shape class {name} cannot name a regressor")
    if not records:
        raise SystemExit(f"No models in split {split}")
    return records, classes


def load_clouds(records: list[dict]) -> list[np.ndarray]:
    clouds = []
    for record in records:
        with np.load(WORKSPACE / record["cloud"]) as saved:
            clouds.append(saved["points"].astype(np.float32))
    return clouds


def direction(value, fallback: np.ndarray) -> np.ndarray:
    if value is None:
        vector = fallback.astype(np.float32)
    else:
        vector = np.asarray(value, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError("Direction is zero")
    return vector / norm


def perpendicular(forward: np.ndarray) -> np.ndarray:
    axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if abs(float(forward[0])) > 0.9:
        axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    vector = np.cross(forward, axis)
    return direction(vector, axis)


def sample_example(cloud: np.ndarray, forward: np.ndarray, up: np.ndarray, geometry: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    chosen = np.random.choice(len(cloud), POINT_COUNT, replace=len(cloud) < POINT_COUNT)
    points = cloud[chosen].copy()
    rotation = random_rotation()
    points[:, :3] = points[:, :3] @ rotation
    points[:, 3:] = points[:, 3:] @ rotation
    forward = forward @ rotation
    up = up @ rotation
    if geometry:
        scale = np.random.uniform(0.67, 1.5, size=3).astype(np.float32)
        points[:, :3] *= scale
        points[:, 3:] /= scale
        points[:, 3:] /= np.clip(np.linalg.norm(points[:, 3:], axis=1, keepdims=True), 1e-8, None)
        forward = forward * scale
        up = up * scale
        points[:, :3] += np.random.normal(0.0, 0.02, size=points[:, :3].shape).astype(np.float32)
        points[:, :3] += np.random.uniform(-0.2, 0.2, size=3).astype(np.float32)
        keep = max(1, int(round(POINT_COUNT * (1 - np.random.uniform(0, 0.875)))))
        kept = points[np.random.choice(POINT_COUNT, keep, replace=False)]
        if keep < POINT_COUNT:
            extra = kept[np.random.randint(0, keep, size=POINT_COUNT - keep)]
            kept = np.concatenate([kept, extra], axis=0)
        np.random.shuffle(kept)
        points = kept
    return points.astype(np.float32), direction(forward, forward), direction(up, up)


class SpacecraftDataset(Dataset):
    def __init__(self, records: list[dict], clouds: list[np.ndarray], classes: list[str], copies: int, geometry: bool):
        self.records = records
        self.clouds = clouds
        self.classes = classes
        self.copies = copies
        self.geometry = geometry
        self.class_index = {name: index for index, name in enumerate(classes)}

    def __len__(self) -> int:
        return len(self.records) * self.copies

    def __getitem__(self, index: int):
        record = self.records[index % len(self.records)]
        forward = direction(record["forward"], np.ones(3, dtype=np.float32))
        up = direction(record["up"], perpendicular(forward))
        points, forward, up = sample_example(self.clouds[index % len(self.records)], forward, up, self.geometry)
        return (
            torch.from_numpy(points),
            self.class_index[record["shape_class"]],
            torch.from_numpy(forward),
            torch.from_numpy(up),
            int(record["symmetry"]),
            bool(record["allow_forward_flip"]),
            bool(record["allow_up_flip"]),
        )


def chosen_angles(predicted_forward, predicted_up, target_forward, target_up, symmetry, allow_forward, allow_up):
    def angle(left, right):
        return vector_angle_loss(left, right) / 2

    best_forward = angle(predicted_forward, target_forward)
    best_up = angle(predicted_up, target_up)
    best_sum = best_forward + best_up
    for flip_forward, flip_up in ((True, False), (False, True), (True, True)):
        allowed = torch.ones(predicted_forward.shape[0], dtype=torch.bool, device=predicted_forward.device)
        if flip_forward:
            allowed = allowed & allow_forward
        if flip_up:
            allowed = allowed & allow_up
        candidate_forward = angle(predicted_forward, -target_forward if flip_forward else target_forward)
        candidate_up = angle(predicted_up, -target_up if flip_up else target_up)
        candidate_sum = candidate_forward + candidate_up
        take = allowed & (candidate_sum < best_sum)
        best_forward = torch.where(take, candidate_forward, best_forward)
        best_up = torch.where(take, candidate_up, best_up)
        best_sum = torch.where(take, candidate_sum, best_sum)
    type3 = symmetry == 3
    return torch.where(type3, angle(predicted_forward, target_forward), best_forward), torch.where(type3, torch.zeros_like(best_up), best_up)


def regression_terms(model: SpacecraftTRFE, features, class_index, target_forward, target_up, symmetry, allow_forward, allow_up):
    losses = []
    forward_angles = []
    up_angles = []
    determinants = []
    for index, name in enumerate(model.shape_classes):
        chosen = class_index == index
        if not bool(chosen.any()):
            continue
        rotation, forward, up = model.regressors[name](features[chosen])
        sample_loss = symmetry_regression_loss(
            forward, up, target_forward[chosen], target_up[chosen], symmetry[chosen], allow_forward[chosen], allow_up[chosen],
        )
        with torch.no_grad():
            sample_forward, sample_up = chosen_angles(
                forward.detach(), up.detach(), target_forward[chosen], target_up[chosen], symmetry[chosen], allow_forward[chosen], allow_up[chosen],
            )
            determinants.append(torch.linalg.det(rotation.detach()))
        losses.append(sample_loss)
        forward_angles.append(sample_forward)
        up_angles.append(sample_up)
    return torch.cat(losses), torch.cat(forward_angles), torch.cat(up_angles), torch.cat(determinants)


def run_epoch(model, loader, device, optimizer, max_steps: int | None) -> dict:
    training = optimizer is not None
    model.train(training)
    totals = {key: 0.0 for key in ("loss", "classification", "regression", "forward_rad", "up_rad")}
    correct = 0
    seen = 0
    for step, batch in enumerate(loader, start=1):
        points, class_index, target_forward, target_up, symmetry, allow_forward, allow_up = batch
        points = points.to(device)
        class_index = class_index.to(device)
        target_forward = target_forward.to(device)
        target_up = target_up.to(device)
        symmetry = symmetry.to(device)
        allow_forward = allow_forward.to(device)
        allow_up = allow_up.to(device)
        with torch.set_grad_enabled(training):
            features = model.encoder(points)
            logits = model.classifier(features)
            classification = F.cross_entropy(logits, class_index)
            regression, forward_angle, up_angle, determinants = regression_terms(
                model, features, class_index, target_forward, target_up, symmetry, allow_forward, allow_up,
            )
            regression_mean = regression.mean()
            loss = classification + regression_mean
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        count = len(class_index)
        totals["loss"] += float(loss.item()) * count
        totals["classification"] += float(classification.item()) * count
        totals["regression"] += float(regression_mean.item()) * count
        totals["forward_rad"] += float(forward_angle.sum().item())
        totals["up_rad"] += float(up_angle.sum().item())
        correct += int((logits.argmax(dim=1) == class_index).sum().item())
        seen += count
        if max_steps is not None and step >= max_steps:
            finite = bool(torch.isfinite(loss).item() and torch.isfinite(determinants).all().item())
            determinant = float(determinants.mean().item())
            print(
                f"smoke loss {loss.item():.4f} cls {classification.item():.4f} reg {regression_mean.item():.4f} "
                f"finite {finite} det {determinant:.6f} logits {tuple(logits.shape)}",
                flush=True,
            )
            if not finite or abs(determinant - 1) > 1e-3:
                raise SystemExit(1)
            raise SystemExit(0)
    return {
        "loss": totals["loss"] / seen,
        "classification": totals["classification"] / seen,
        "regression": totals["regression"] / seen,
        "axis_loss": totals["regression"] / seen,
        "accuracy": correct / seen,
        "forward_deg": totals["forward_rad"] / seen * 180 / np.pi,
        "up_deg": totals["up_rad"] / seen * 180 / np.pi,
        "samples": seen,
    }


def save_checkpoint(path: Path, model, optimizer, epoch: int, classes: list[str], args, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "finetune",
        "epoch": epoch,
        "encoder": model.encoder.state_dict(),
        "classifier": model.classifier.state_dict(),
        "regressors": model.regressors.state_dict(),
        "optimizer": optimizer.state_dict(),
        "shape_classes": classes,
        "val": metrics,
        "config": {
            "neighbors": args.neighbors,
            "local_channels": args.local_channels,
            "global_channels": args.global_channels,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "rotations_per_shape": args.rotations_per_shape,
            "epochs": args.epochs,
        },
    }
    temporary = path.parent / f".{path.name}.tmp"
    torch.save(payload, temporary)
    temporary.replace(path)


def build_model(classes: list[str], config: dict, device: torch.device) -> SpacecraftTRFE:
    return SpacecraftTRFE(classes, config["neighbors"], config["local_channels"], config["global_channels"]).to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=DEFAULT_INIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rotations-per-shape", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after this many training steps. Used to check one batch.")
    args = parser.parse_args()
    if args.batch_size < 2:
        raise SystemExit("Batch size must be at least 2 because the encoder uses batch normalization.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    train_records, classes = load_records("train")
    val_records, val_classes = load_records("val")
    test_records, test_classes = load_records("test")
    if val_classes != classes or test_classes != classes:
        raise SystemExit("Shape classes differ between splits")
    config = {"neighbors": 32, "local_channels": 128, "global_channels": 1024}
    model = build_model(classes, config, device)
    optimizer = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.classifier.parameters()) + list(model.regressors.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    start_epoch = 1
    best_axis = float("inf")
    if args.resume is not None:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        if saved.get("shape_classes") != classes:
            raise SystemExit("Resume checkpoint classes do not match the annotations")
        model.encoder.load_state_dict(saved["encoder"])
        model.classifier.load_state_dict(saved["classifier"])
        model.regressors.load_state_dict(saved["regressors"])
        optimizer.load_state_dict(saved["optimizer"])
        config.update(saved["config"])
        start_epoch = int(saved["epoch"]) + 1
        best_axis = float(saved.get("val", {}).get("axis_loss", best_axis))
    else:
        saved = torch.load(args.init, map_location=device, weights_only=False)
        config.update(saved["config"])
        model = build_model(classes, config, device)
        model.encoder.load_state_dict(saved["encoder"])
        optimizer = torch.optim.Adam(
            list(model.encoder.parameters()) + list(model.classifier.parameters()) + list(model.regressors.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    args.neighbors = config["neighbors"]
    args.local_channels = config["local_channels"]
    args.global_channels = config["global_channels"]

    train_set = SpacecraftDataset(train_records, load_clouds(train_records), classes, args.rotations_per_shape, geometry=True)
    val_set = SpacecraftDataset(val_records, load_clouds(val_records), classes, copies=1, geometry=False)
    test_set = SpacecraftDataset(test_records, load_clouds(test_records), classes, copies=1, geometry=False)
    loader_kwargs = {"num_workers": args.workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "classes.json").write_text(json.dumps(classes, indent=2) + "\n", encoding="utf-8")
    print(
        f"device {device} models {len(train_records)}/{len(val_records)}/{len(test_records)} "
        f"classes {classes} epoch_samples {len(train_set)} batch {args.batch_size}",
        flush=True,
    )
    history = args.output / "history.jsonl"
    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, optimizer, args.max_steps)
        val_metrics = run_epoch(model, val_loader, device, None, None)
        with history.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"epoch": epoch, "train": train_metrics, "val": val_metrics}) + "\n")
        save_checkpoint(args.output / "last.pt", model, optimizer, epoch, classes, args, val_metrics)
        if val_metrics["axis_loss"] < best_axis:
            best_axis = val_metrics["axis_loss"]
            save_checkpoint(args.output / "best.pt", model, optimizer, epoch, classes, args, val_metrics)
        print(
            f"epoch {epoch}/{args.epochs} train loss {train_metrics['loss']:.4f} "
            f"cls {train_metrics['classification']:.4f}/{train_metrics['accuracy']:.4f} "
            f"reg {train_metrics['regression']:.4f} val axis {val_metrics['axis_loss']:.4f} "
            f"acc {val_metrics['accuracy']:.4f} forward {val_metrics['forward_deg']:.2f} deg",
            flush=True,
        )
    test_metrics = run_epoch(model, test_loader, device, None, None)
    (args.output / "test.json").write_text(json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8")
    print(
        f"test axis {test_metrics['axis_loss']:.4f} acc {test_metrics['accuracy']:.4f} "
        f"forward {test_metrics['forward_deg']:.2f} deg up {test_metrics['up_deg']:.2f} deg",
        flush=True,
    )


if __name__ == "__main__":
    main()
