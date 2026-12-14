"""Pretrain the TRFE encoder on aligned ModelNet40.

The paper rotates every shape 100 times, trains a 40-way classifier for 400
epochs, then discards that classifier and keeps the encoder. Rotations are
drawn online from SO(3). Geometry noise, translation, anisotropic scale, and
point dropout follow the training recipe; solar-panel articulation belongs to
the spacecraft fine-tuning set and is not applied here.

last.pt is replaced on a timer, after every finished epoch, and when training
stops. A crash keeps the previous last.pt. Resume with --resume last.pt.

    touch trfe/outputs/pretrain_modelnet/SAVE
    touch trfe/outputs/pretrain_modelnet/STOP

Run from the workspace root:

    source smooth220_repro/env.sh
    python -m trfe.pretrain_modelnet
"""

from __future__ import annotations

import argparse
import json
import random
import signal
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from trfe.model import TRFENet

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "processed" / "modelnet40"
DEFAULT_OUTPUT = ROOT / "outputs" / "pretrain_modelnet"
CLOCK = ZoneInfo("Asia/Shanghai")
STOP_REQUEST = {"signal": 0}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def install_stop_signals() -> None:
    def handle(signum, _frame):
        if STOP_REQUEST["signal"]:
            raise KeyboardInterrupt
        STOP_REQUEST["signal"] = signum
        print(f"stop requested by signal {signum}; saving after this step", flush=True)

    signal.signal(signal.SIGINT, handle)
    signal.signal(signal.SIGTERM, handle)


def random_rotation() -> np.ndarray:
    matrix, triangular = np.linalg.qr(np.random.normal(size=(3, 3)))
    diagonal = np.sign(np.diag(triangular))
    diagonal[diagonal == 0] = 1
    matrix = matrix * diagonal
    if np.linalg.det(matrix) < 0:
        matrix[:, 0] *= -1
    return matrix.astype(np.float32)


def augment(cloud: np.ndarray, geometry: bool) -> np.ndarray:
    points = cloud.copy()
    rotation = random_rotation()
    points[:, :3] = points[:, :3] @ rotation
    points[:, 3:] = points[:, 3:] @ rotation
    if not geometry:
        return points
    scale = np.random.uniform(0.67, 1.5, size=3).astype(np.float32)
    points[:, :3] *= scale
    points[:, 3:] /= scale
    points[:, 3:] /= np.clip(np.linalg.norm(points[:, 3:], axis=1, keepdims=True), 1e-8, None)
    points[:, :3] += np.random.normal(0, 0.02, size=points[:, :3].shape).astype(np.float32)
    points[:, :3] += np.random.uniform(-0.2, 0.2, size=3).astype(np.float32)
    drop = np.random.uniform(0, 0.875)
    keep = max(1, int(round(len(points) * (1 - drop))))
    chosen = np.random.choice(len(points), keep, replace=False)
    kept = points[chosen]
    if keep < len(points):
        extra = kept[np.random.randint(0, keep, size=len(points) - keep)]
        kept = np.concatenate([kept, extra], axis=0)
    np.random.shuffle(kept)
    return kept


class ModelNetDataset(Dataset):
    def __init__(self, points: np.ndarray, labels: np.ndarray, copies: int, geometry: bool):
        self.points = points
        self.labels = labels
        self.copies = copies
        self.geometry = geometry

    def __len__(self) -> int:
        return len(self.labels) * self.copies

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        shape = index % len(self.labels)
        cloud = augment(self.points[shape], self.geometry)
        return torch.from_numpy(cloud), int(self.labels[shape])


def load_split(root: Path, split: str, limit: int | None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    files = sorted((root / split).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No ModelNet npz files in {root / split}")
    classes = [path.stem for path in files]
    points = []
    labels = []
    for index, path in enumerate(files):
        with np.load(path) as saved:
            cloud = saved["points"].astype(np.float32)
        if limit is not None:
            cloud = cloud[:limit]
        points.append(cloud)
        labels.append(np.full(len(cloud), index, dtype=np.int64))
    return np.concatenate(points, axis=0), np.concatenate(labels, axis=0), classes


def worker_seed(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def stop_reason(args: argparse.Namespace) -> str | None:
    if STOP_REQUEST["signal"]:
        return f"signal {STOP_REQUEST['signal']}"
    if args.stop_at is not None and datetime.now(CLOCK) >= args.stop_at:
        return f"deadline {args.stop_at.strftime('%Y-%m-%d %H:%M %Z')}"
    stop_file = args.output / "STOP"
    if stop_file.is_file():
        stop_file.unlink()
        return "STOP file"
    return None


def run_epoch(model: TRFENet, loader: DataLoader, device: torch.device, optimizer: torch.optim.Optimizer | None, log_every: int, on_step=None) -> tuple[dict, str | None]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    seen = 0
    step = 0
    started = time.time()
    reason = None
    iterator = iter(loader)
    while True:
        try:
            points, labels = next(iterator)
        except StopIteration:
            break
        except RuntimeError as exc:
            if STOP_REQUEST["signal"]:
                reason = f"signal {STOP_REQUEST['signal']}"
                break
            raise exc
        step += 1
        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            logits = model.classify(points)
            loss = F.cross_entropy(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += float(loss.item()) * len(labels)
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        seen += len(labels)
        if training and step % log_every == 0:
            elapsed = time.time() - started
            print(
                f"  step {step}/{len(loader)} loss {total_loss / seen:.4f} acc {correct / seen:.4f} "
                f"{seen / elapsed:.1f} samples/s",
                flush=True,
            )
        if training and on_step is not None:
            reason = on_step(step)
            if reason:
                break
    metrics = {"loss": total_loss / max(seen, 1), "accuracy": correct / max(seen, 1), "samples": seen, "steps": step}
    return metrics, reason


def save_checkpoint(path: Path, model: TRFENet, optimizer: torch.optim.Optimizer, epoch: int, classes: list[str], args: argparse.Namespace, val: dict, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "encoder": model.encoder.state_dict(),
        "classifier": model.classifier.state_dict(),
        "optimizer": optimizer.state_dict(),
        "classes": classes,
        "val": val,
        "transfer": "Load encoder for fine-tuning and discard classifier. Create a new classifier and one regressor per spacecraft shape class.",
        "config": {
            "neighbors": args.neighbors,
            "local_channels": args.local_channels,
            "global_channels": args.global_channels,
            "classes": len(classes),
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "paper_batch_size": 512,
            "rotations_per_shape": args.rotations_per_shape,
        },
    }
    if extra:
        payload.update(extra)
    temporary = path.parent / f".{path.name}.tmp"
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rotations-per-shape", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--neighbors", type=int, default=32)
    parser.add_argument("--local-channels", type=int, default=128)
    parser.add_argument("--global-channels", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--limit-shapes", type=int, default=None, help="Keep this many shapes from each class. Used for a short run.")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--stop-at", default=None, help="Asia/Shanghai time as YYYY-MM-DD HH:MM. Save and exit at this time.")
    parser.add_argument("--save-every", type=float, default=300, help="Seconds between overwrites of last.pt during an epoch.")
    args = parser.parse_args()
    if args.batch_size < 2:
        raise SystemExit("Batch size must be at least 2 because the encoder uses batch normalization.")
    if args.stop_at is not None:
        args.stop_at = datetime.strptime(args.stop_at, "%Y-%m-%d %H:%M").replace(tzinfo=CLOCK)

    install_stop_signals()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_points, train_labels, classes = load_split(args.data, "train", args.limit_shapes)
    val_points, val_labels, val_classes = load_split(args.data, "test", args.limit_shapes)
    if classes != val_classes:
        raise SystemExit("Train and test class lists differ.")
    model = TRFENet(len(classes), args.neighbors, args.local_channels, args.global_channels).to(device)
    optimizer = torch.optim.Adam(list(model.encoder.parameters()) + list(model.classifier.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    start_epoch = 1
    best_accuracy = -1.0
    last_val: dict = {}
    if args.resume is not None:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        model.encoder.load_state_dict(saved["encoder"])
        model.classifier.load_state_dict(saved["classifier"])
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch = int(saved["epoch"]) + 1
        last_val = dict(saved.get("val") or {})
        best_accuracy = float(last_val.get("accuracy", -1.0))
        best_path = args.output / "best.pt"
        if best_path.is_file():
            best_saved = torch.load(best_path, map_location=device, weights_only=False)
            best_accuracy = max(best_accuracy, float(best_saved.get("val", {}).get("accuracy", -1.0)))

    train_set = ModelNetDataset(train_points, train_labels, args.rotations_per_shape, geometry=True)
    val_set = ModelNetDataset(val_points, val_labels, copies=1, geometry=False)
    loader_kwargs = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": worker_seed,
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=False, **loader_kwargs)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "classes.json").write_text(json.dumps(classes, indent=2) + "\n", encoding="utf-8")
    steps = len(train_loader) * (args.epochs - start_epoch + 1)
    now = datetime.now(CLOCK)
    print(
        f"device {device} shapes {len(train_labels)}/{len(val_labels)} classes {len(classes)} "
        f"epoch_samples {len(train_set)} batch {args.batch_size} steps {steps}",
        flush=True,
    )
    print(f"clock {now.strftime('%Y-%m-%d %H:%M %Z')} save_every {args.save_every:.0f}s", flush=True)
    if args.stop_at is not None:
        print(f"stop at {args.stop_at.strftime('%Y-%m-%d %H:%M %Z')}", flush=True)
    print(f"touch {args.output / 'SAVE'} to checkpoint, or {args.output / 'STOP'} to checkpoint and exit", flush=True)
    if args.batch_size != 512:
        print("Paper batch size is 512. This run uses a smaller batch so the 16 GB GPU can hold the pairwise distances.", flush=True)

    history = args.output / "history.jsonl"
    save_state = {"saved_at": time.time()}

    def remember(epoch: int, train_metrics: dict, val_metrics: dict, partial: bool) -> None:
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics, "partial": partial}
        with history.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def publish(path: Path, epoch: int, val_metrics: dict, extra: dict | None = None) -> None:
        save_checkpoint(path, model, optimizer, epoch, classes, args, val_metrics, extra)
        save_state["saved_at"] = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        reason = stop_reason(args)
        if reason:
            print(f"stop before epoch {epoch}: {reason}", flush=True)
            break

        def on_step(step: int, epoch=epoch) -> str | None:
            pending = stop_reason(args)
            save_file = args.output / "SAVE"
            manual = save_file.is_file()
            if manual:
                save_file.unlink()
            if pending or manual or time.time() - save_state["saved_at"] >= args.save_every:
                publish(
                    args.output / "last.pt",
                    epoch - 1,
                    last_val,
                    {"in_progress_epoch": epoch, "step": step, "steps_per_epoch": len(train_loader)},
                )
                print(f"  checkpoint last.pt during epoch {epoch} step {step}/{len(train_loader)}", flush=True)
            return pending

        train_metrics, reason = run_epoch(model, train_loader, device, optimizer, args.log_every, on_step)
        if reason:
            val_metrics, _ = run_epoch(model, val_loader, device, None, args.log_every)
            remember(epoch, train_metrics, val_metrics, partial=True)
            publish(
                args.output / "last.pt",
                epoch - 1,
                val_metrics,
                {"in_progress_epoch": epoch, "step": train_metrics["steps"], "steps_per_epoch": len(train_loader), "partial": True},
            )
            if val_metrics["accuracy"] > best_accuracy:
                best_accuracy = val_metrics["accuracy"]
                publish(args.output / "best.pt", epoch, val_metrics, {"partial": True})
            print(
                f"stopped during epoch {epoch}/{args.epochs} at step {train_metrics['steps']}/{len(train_loader)}: {reason}",
                flush=True,
            )
            print(
                f"partial train {train_metrics['loss']:.4f}/{train_metrics['accuracy']:.4f} "
                f"val {val_metrics['loss']:.4f}/{val_metrics['accuracy']:.4f}",
                flush=True,
            )
            print(f"resume with --resume {args.output / 'last.pt'}", flush=True)
            break

        val_metrics, _ = run_epoch(model, val_loader, device, None, args.log_every)
        last_val = val_metrics
        remember(epoch, train_metrics, val_metrics, partial=False)
        publish(args.output / "last.pt", epoch, val_metrics)
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            publish(args.output / "best.pt", epoch, val_metrics)
        print(
            f"epoch {epoch}/{args.epochs} train {train_metrics['loss']:.4f}/{train_metrics['accuracy']:.4f} "
            f"val {val_metrics['loss']:.4f}/{val_metrics['accuracy']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
