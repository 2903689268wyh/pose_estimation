"""Relative pose errors between sensor-centric tracking and body-centric labels.

The tracker pose and target_to_camera_opencv both map object points into the OpenCV camera.
A constant change of object frame cancels in the motion from camera i to camera j:

    T_j_from_i = T_j @ inv(T_i)

Translations stored by the tracker are in tracker units and are multiplied by meters_per_unit
before comparison. ER is the relative rotation angle in radians. ET is the relative translation
error divided by the ground-truth relative translation length. EP is the mean of ER + ET.

    python -m smooth220_repro.evaluate --labels pose_labels.jsonl --poses ob_in_cam --meters-per-unit 100 --output metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def as_pose(value) -> np.ndarray:
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Expected a finite 4x4 pose")
    return pose


def scale_translation(pose: np.ndarray, meters_per_unit: float) -> np.ndarray:
    scaled = as_pose(pose).copy()
    scaled[:3, 3] *= float(meters_per_unit)
    return scaled


def relative_camera_motion(pose_i: np.ndarray, pose_j: np.ndarray) -> np.ndarray:
    return as_pose(pose_j) @ np.linalg.inv(as_pose(pose_i))


def rotation_angle(rotation: np.ndarray) -> float:
    cosine = (float(np.trace(rotation[:3, :3])) - 1.0) * 0.5
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return float(np.arccos(cosine))


def relative_errors(gt_i, gt_j, est_i, est_j, meters_per_unit: float) -> dict:
    gt_motion = relative_camera_motion(gt_i, gt_j)
    est_motion = relative_camera_motion(
        scale_translation(est_i, meters_per_unit),
        scale_translation(est_j, meters_per_unit),
    )
    rotation_delta = est_motion[:3, :3].T @ gt_motion[:3, :3]
    er = rotation_angle(rotation_delta)
    translation_gt = gt_motion[:3, 3]
    translation_norm = float(np.linalg.norm(translation_gt))
    if translation_norm <= 1e-8:
        raise ValueError("Ground-truth relative translation is zero; ET is undefined")
    et = float(np.linalg.norm(est_motion[:3, 3] - translation_gt) / translation_norm)
    return {"ER": er, "ET": et}


def evaluate_sequence(gt_poses: list[np.ndarray], est_poses: list[np.ndarray], meters_per_unit: float) -> dict:
    if len(gt_poses) != len(est_poses):
        raise ValueError(f"Pose count mismatch: gt={len(gt_poses)} est={len(est_poses)}")
    if len(gt_poses) < 2:
        raise ValueError("At least two poses are required")
    steps = [
        relative_errors(gt_poses[i], gt_poses[i + 1], est_poses[i], est_poses[i + 1], meters_per_unit)
        for i in range(len(gt_poses) - 1)
    ]
    er = float(np.mean([step["ER"] for step in steps]))
    et = float(np.mean([step["ET"] for step in steps]))
    return {
        "count": len(steps),
        "ER_rad": er,
        "ET": et,
        "EP": er + et,
        "steps": steps,
        "meters_per_unit": float(meters_per_unit),
    }


def load_pose_txt(path: Path) -> np.ndarray:
    pose = np.loadtxt(path, dtype=np.float64)
    return as_pose(pose.reshape(4, 4))


def load_tracked_poses(pose_dir: Path, frame_ids: list[str]) -> list[np.ndarray]:
    poses = []
    missing = []
    for frame_id in frame_ids:
        path = Path(pose_dir) / f"{frame_id}.txt"
        if not path.is_file():
            missing.append(frame_id)
        else:
            poses.append(load_pose_txt(path))
    if missing:
        preview = ", ".join(missing[:12])
        raise FileNotFoundError(f"Missing tracked poses: {preview}")
    return poses


def evaluate_files(labels_path: Path, pose_dir: Path, meters_per_unit: float, frame_ids: list[str] | None = None) -> dict:
    rows = []
    for line in Path(labels_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows.append(row)
    if frame_ids is None:
        frame_ids = [f"{int(row['frame_index']):06d}" for row in rows]
    by_id = {f"{int(row['frame_index']):06d}": as_pose(row["target_to_camera_opencv"]) for row in rows}
    missing = [frame_id for frame_id in frame_ids if frame_id not in by_id]
    if missing:
        raise KeyError(f"Labels have no pose for {', '.join(missing[:12])}")
    gt = [by_id[frame_id] for frame_id in frame_ids]
    est = load_tracked_poses(pose_dir, frame_ids)
    return evaluate_sequence(gt, est, meters_per_unit)


def write_metrics(path: Path, metrics: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True, help="Directory of ob_in_cam txt files")
    parser.add_argument("--meters-per-unit", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        metrics = evaluate_files(args.labels, args.poses, args.meters_per_unit)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(exc, file=sys.stderr)
        return 1
    write_metrics(args.output, metrics)
    print(
        f"ER={metrics['ER_rad']:.6g} rad  ET={metrics['ET']:.6g}  EP={metrics['EP']:.6g}  "
        f"steps={metrics['count']}  wrote {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
