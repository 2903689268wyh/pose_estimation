"""Draw the pose-tracking and reconstruction steps stored by a smooth220 run.

Outputs land in ``<run>/viz``:

1. RGB, mask, and metric depth, plus the 400 px canvas LoFTR actually sees.
2. LoFTR matches before RANSAC.
3. RANSAC inliers.
4. Bundle-adjustment matches, keyframes, and the pose-graph update.
5. Relative pose error and the range-times-tilt translation.
6. Neural SDF products when the reconstruction process saved them.
7. A note for the target-reference-frame network, which has no public weights.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluate import load_pose_txt, relative_camera_motion, rotation_angle, scale_translation

STAGES = ("before_ransac", "after_ransac", "BA")
STAGE_DIR = {
    "before_ransac": "02_loftr",
    "after_ransac": "03_ransac",
    "BA": "04_pose_graph",
}


def load_scale(run_dir: Path) -> dict:
    path = run_dir / "video" / "scale.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing scale file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def frame_ids(track_dir: Path) -> list[str]:
    pose_dir = track_dir / "ob_in_cam"
    return sorted(path.stem for path in pose_dir.glob("*.txt"))


def read_uvs(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 4:
            rows.append([float(part) for part in parts[:4]])
    if not rows:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def match_index(track_dir: Path, frame_id: str) -> dict[str, dict[str, Path]]:
    folder = track_dir / frame_id
    found: dict[str, dict[str, Path]] = {}
    prefix = f"{frame_id}_match_"
    for path in folder.glob(f"{prefix}*_uvs.txt"):
        body = path.name[: -len("_uvs.txt")][len(prefix) :]
        for stage in STAGES:
            suffix = f"_{stage}"
            if body.endswith(suffix):
                other = body[: -len(suffix)]
                found.setdefault(other, {})[stage] = path
                break
    return found


def read_pose_stack(path: Path) -> np.ndarray:
    values = np.loadtxt(path, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[1] != 4 or values.shape[0] % 4 != 0:
        raise ValueError(f"Unexpected pose stack in {path}")
    return values.reshape(-1, 4, 4)


def read_image(path: Path, unchanged: bool = False) -> np.ndarray | None:
    if not path.is_file():
        return None
    flag = cv2.IMREAD_UNCHANGED if unchanged else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), flag)
    if image is None:
        return None
    if not unchanged and image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def mask_binary(mask: np.ndarray | None) -> np.ndarray | None:
    if mask is None:
        return None
    if mask.ndim == 3:
        mask = mask.max(axis=2)
    return mask > 0


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def sample_ids(ids: list[str], count: int = 5) -> list[str]:
    if len(ids) <= count:
        return list(ids)
    positions = np.linspace(0, len(ids) - 1, count)
    chosen = []
    for position in positions:
        frame_id = ids[int(round(position))]
        if frame_id not in chosen:
            chosen.append(frame_id)
    if ids[1] not in chosen and len(ids) > 1:
        chosen.insert(1, ids[1])
    return chosen


def save_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def draw_inputs(track_dir: Path, meters_per_unit: float, frame_id: str, out_dir: Path) -> dict:
    color = read_image(track_dir / "color" / f"{frame_id}.png")
    mask = mask_binary(read_image(track_dir / "mask" / f"{frame_id}.png", unchanged=True))
    depth_raw = read_image(track_dir / "depth" / f"{frame_id}.png", unchanged=True)
    if color is None or mask is None or depth_raw is None:
        raise FileNotFoundError(f"Frame {frame_id} is missing color, mask, or depth")
    depth_m = depth_raw.astype(np.float64) / 1000.0 * meters_per_unit
    box = mask_bbox(mask)
    if box is None:
        raise RuntimeError(f"Frame {frame_id} mask is empty")
    x0, y0, x1, y1 = box
    pad = 30
    height, width = mask.shape
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(width - 1, x1 + pad), min(height - 1, y1 + pad)
    target_w = x1 - x0 + 1
    target_h = y1 - y0 + 1

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    overview = color.copy()
    cv2.rectangle(overview, (x0, y0), (x1, y1), (255, 80, 40), 2)
    axes[0].imshow(overview)
    axes[0].set_title(f"{frame_id}  {width}x{height}")
    zoom = color[cy0 : cy1 + 1, cx0 : cx1 + 1].copy()
    overlay = zoom.copy()
    overlay[mask[cy0 : cy1 + 1, cx0 : cx1 + 1]] = (
        0.55 * overlay[mask[cy0 : cy1 + 1, cx0 : cx1 + 1]] + np.array([40, 180, 255]) * 0.45
    ).astype(np.uint8)
    axes[1].imshow(overlay)
    axes[1].set_title(f"mask {target_w}x{target_h} px")
    crop_mask = mask[cy0 : cy1 + 1, cx0 : cx1 + 1]
    crop_depth = depth_m[cy0 : cy1 + 1, cx0 : cx1 + 1]
    positive = crop_mask & (crop_depth > 0)
    valid = crop_depth[positive]
    shown = np.ma.masked_where(~positive, crop_depth)
    image = axes[2].imshow(shown, cmap="viridis", vmin=float(valid.min()) if valid.size else None, vmax=float(valid.max()) if valid.size else None)
    fig.colorbar(image, ax=axes[2], fraction=0.046)
    if valid.size:
        axes[2].set_title(f"depth {valid.min():.2f}-{valid.max():.2f} m")
    else:
        axes[2].set_title("depth")
    small = cv2.resize(color, (400, 400), interpolation=cv2.INTER_AREA)
    sx, sy = 400.0 / width, 400.0 / height
    cv2.rectangle(
        small,
        (int(round(x0 * sx)), int(round(y0 * sy))),
        (int(round(x1 * sx)), int(round(y1 * sy))),
        (255, 80, 40),
        1,
    )
    axes[3].imshow(small)
    axes[3].set_title(f"LoFTR 400  ~{target_w * sx:.0f}x{target_h * sy:.0f} px")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    out = out_dir / "01_inputs" / f"{frame_id}.png"
    save_figure(out)
    return {
        "frame": frame_id,
        "image": [width, height],
        "target_px": [target_w, target_h],
        "loftr_px": [target_w * sx, target_h * sy],
        "depth_min_m": float(valid.min()) if valid.size else None,
        "depth_max_m": float(valid.max()) if valid.size else None,
        "depth_span_m": float(valid.max() - valid.min()) if valid.size else None,
    }


def draw_matches(track_dir: Path, frame_id: str, other_id: str, stage: str, path: Path, out_dir: Path) -> dict:
    uvs = read_uvs(path)
    image_a = read_image(track_dir / "color" / f"{frame_id}.png")
    image_b = read_image(track_dir / "color" / f"{other_id}.png")
    if image_a is None or image_b is None:
        raise FileNotFoundError(f"Missing color for match {frame_id} {other_id}")
    shift = np.linalg.norm(uvs[:, 0:2] - uvs[:, 2:4], axis=1) if len(uvs) else np.zeros(0)
    if len(uvs):
        points = np.vstack([uvs[:, 0:2], uvs[:, 2:4]])
        x0, y0 = points.min(axis=0) - 40
        x1, y1 = points.max(axis=0) + 40
    else:
        x0 = y0 = 0
        x1 = image_a.shape[1] - 1
        y1 = image_a.shape[0] - 1
    x0, y0 = int(max(0, np.floor(x0))), int(max(0, np.floor(y0)))
    x1 = int(min(image_a.shape[1] - 1, np.ceil(x1)))
    y1 = int(min(image_a.shape[0] - 1, np.ceil(y1)))
    crop_a = image_a[y0 : y1 + 1, x0 : x1 + 1]
    crop_b = image_b[y0 : y1 + 1, x0 : x1 + 1]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    axes[0].imshow(crop_a)
    axes[1].imshow(crop_b)
    step = max(1, len(uvs) // 120)
    for u0, v0, u1, v1 in uvs[::step]:
        axes[0].plot([u0 - x0, u1 - x0], [v0 - y0, v1 - y0], color="#ff5a36", linewidth=0.6, alpha=0.8)
        axes[0].scatter([u0 - x0], [v0 - y0], s=6, c="#1f4b99")
        axes[1].scatter([u1 - x0], [v1 - y0], s=6, c="#1f4b99")
    median = float(np.median(shift)) if shift.size else 0.0
    axes[0].set_title(f"{frame_id}  {len(uvs)} matches")
    axes[1].set_title(f"{other_id}  median shift {median:.2f} px")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle(stage.replace("_", " "))
    out = out_dir / STAGE_DIR[stage] / f"{frame_id}_match_{other_id}_{stage}.png"
    save_figure(out)
    return {"frame": frame_id, "other": other_id, "stage": stage, "count": int(len(uvs)), "median_shift_px": median}


def collect_match_stats(track_dir: Path, ids: list[str]) -> list[dict]:
    rows = []
    for frame_id in ids:
        matches = match_index(track_dir, frame_id)
        previous = f"{int(frame_id) - 1:06d}"
        row = {"frame": frame_id}
        for label, other in (("neighbor", previous),):
            stages = matches.get(other, {})
            for stage, path in stages.items():
                uvs = read_uvs(path)
                shift = np.linalg.norm(uvs[:, 0:2] - uvs[:, 2:4], axis=1) if len(uvs) else np.zeros(0)
                row[f"{label}_{stage}"] = int(len(uvs))
                row[f"{label}_{stage}_shift_px"] = float(np.median(shift)) if shift.size else None
        for other, stages in matches.items():
            if "BA" not in stages:
                continue
            uvs = read_uvs(stages["BA"])
            shift = np.linalg.norm(uvs[:, 0:2] - uvs[:, 2:4], axis=1) if len(uvs) else np.zeros(0)
            row["ba_count"] = int(len(uvs))
            row["ba_shift_px"] = float(np.median(shift)) if shift.size else None
            row["ba_other"] = other
            break
        rows.append(row)
    return rows


def plot_match_stats(rows: list[dict], out_dir: Path) -> None:
    if not rows:
        return
    frames = [int(row["frame"]) for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    series = (
        ("neighbor_before_ransac", "neighbor before RANSAC", "#1f4b99"),
        ("neighbor_after_ransac", "neighbor after RANSAC", "#d35400"),
        ("ba_count", "bundle adjustment", "#1e8449"),
    )
    for key, label, color in series:
        axes[0].plot(frames, [row.get(key, np.nan) for row in rows], label=label, color=color, linewidth=1.2)
    axes[1].plot(frames, [row.get("neighbor_after_ransac_shift_px", np.nan) for row in rows], color="#d35400", label="neighbor after RANSAC")
    axes[1].plot(frames, [row.get("ba_shift_px", np.nan) for row in rows], color="#1e8449", label="bundle adjustment")
    axes[0].set_ylabel("matches")
    axes[0].legend(frameon=False, ncol=2)
    axes[1].set_ylabel("median shift (px)")
    axes[1].set_ylim(-0.05, 1.0)
    axes[1].set_xlabel("frame")
    axes[0].set_title("Neighbor-frame matches, and bundle adjustment against a keyframe")
    axes[1].legend(frameon=False, ncol=2)
    save_figure(out_dir / "04_pose_graph" / "match_counts.png")


def plot_optimization(track_dir: Path, ids: list[str], meters_per_unit: float, out_dir: Path) -> None:
    xs, deltas = [], []
    for frame_id in ids:
        before = track_dir / frame_id / "opt_before_poses.txt"
        after = track_dir / frame_id / "opt_after_downscale_1.00_poses.txt"
        if not before.is_file() or not after.is_file():
            continue
        pose_before = read_pose_stack(before)[-1]
        pose_after = read_pose_stack(after)[-1]
        delta = (pose_after[:3, 3] - pose_before[:3, 3]) * meters_per_unit
        xs.append(int(frame_id))
        deltas.append(delta)
    if not xs:
        return
    deltas = np.asarray(deltas)
    fig, axis = plt.subplots(figsize=(9, 3.6))
    axis.plot(xs, deltas[:, 0], label="x")
    axis.plot(xs, deltas[:, 1], label="y")
    axis.plot(xs, deltas[:, 2], label="z")
    axis.set_xlabel("frame")
    axis.set_ylabel("pose-graph translation update (m)")
    axis.legend(frameon=False, ncol=3)
    axis.set_title("Last pose in the window, after bundle adjustment minus before")
    save_figure(out_dir / "04_pose_graph" / "optimization_delta.png")


def plot_keyframes(track_dir: Path, ids: list[str], out_dir: Path) -> list[str]:
    last = track_dir / ids[-1] / "keyframes.yml"
    names = []
    if last.is_file():
        for line in last.read_text(encoding="utf-8").splitlines():
            if line.startswith("keyframe_"):
                names.append(line.split(":", 1)[0].replace("keyframe_", ""))
    fig, axis = plt.subplots(figsize=(9, 2.2))
    axis.set_xlim(-1, max(1, len(ids)))
    axis.set_ylim(-0.5, 1.5)
    axis.scatter(range(len(ids)), np.zeros(len(ids)), s=8, c="#bbbbbb", label="tracked")
    key_index = [ids.index(name) for name in names if name in ids]
    axis.scatter(key_index, np.ones(len(key_index)), s=28, c="#d35400", label="keyframe")
    axis.set_yticks([0, 1], ["tracked", "keyframe"])
    axis.set_xlabel("frame index in this run")
    axis.set_title(f"{len(names)} keyframe(s); a new one needs 5 deg from every existing keyframe")
    axis.legend(frameon=False, loc="upper right")
    save_figure(out_dir / "04_pose_graph" / "keyframes.png")
    return names


def pose_series(labels_path: Path, pose_dir: Path, ids: list[str], meters_per_unit: float) -> dict:
    rows = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gt_by_id = {f"{int(row['frame_index']):06d}": np.asarray(row["target_to_camera_opencv"], dtype=np.float64) for row in rows}
    gt = [gt_by_id[frame_id] for frame_id in ids]
    est = [scale_translation(load_pose_txt(pose_dir / f"{frame_id}.txt"), meters_per_unit) for frame_id in ids]
    steps = []
    for index in range(len(ids) - 1):
        gt_motion = relative_camera_motion(gt[index], gt[index + 1])
        est_motion = relative_camera_motion(est[index], est[index + 1])
        rotation_delta = est_motion[:3, :3].T @ gt_motion[:3, :3]
        er = rotation_angle(rotation_delta)
        t_gt = gt_motion[:3, 3]
        t_est = est_motion[:3, 3]
        t_norm = float(np.linalg.norm(t_gt))
        range_m = float(np.linalg.norm(est[index][:3, 3]))
        lever_m = float(er * range_m)
        steps.append(
            {
                "frame": ids[index + 1],
                "ER_rad": er,
                "ER_deg": float(np.degrees(er)),
                "t_gt_m": t_gt.tolist(),
                "t_est_m": t_est.tolist(),
                "t_gt_norm_m": t_norm,
                "t_est_norm_m": float(np.linalg.norm(t_est)),
                "t_error_m": float(np.linalg.norm(t_est - t_gt)),
                "ET": float(np.linalg.norm(t_est - t_gt) / t_norm),
                "range_m": range_m,
                "lever_m": lever_m,
            }
        )
    return {"steps": steps}


def plot_poses(series: dict, out_dir: Path) -> None:
    steps = series["steps"]
    frames = [int(step["frame"]) for step in steps]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    axes[0].plot(frames, [step["ER_deg"] for step in steps], color="#1f4b99")
    axes[0].set_ylabel("rotation error (deg)")
    axes[0].set_title("Relative pose, consecutive frames")
    axes[1].plot(frames, [step["ET"] for step in steps], color="#d35400")
    axes[1].set_ylabel("ET")
    axes[1].set_xlabel("frame")
    save_figure(out_dir / "05_pose" / "relative_errors.png")

    fig, axis = plt.subplots(figsize=(9, 4.2))
    axis.plot(frames, [step["t_gt_norm_m"] for step in steps], label="ground-truth translation", color="#1e8449")
    axis.plot(frames, [step["t_est_norm_m"] for step in steps], label="estimated translation", color="#1f4b99")
    axis.plot(frames, [step["t_error_m"] for step in steps], label="translation difference", color="#d35400")
    axis.plot(frames, [step["lever_m"] for step in steps], label="rotation error x range", color="#7d3c98", linestyle="--")
    axis.set_xlabel("frame")
    axis.set_ylabel("meters")
    axis.legend(frameon=False, ncol=2)
    axis.set_title("A sub-degree tilt at a few hundred meters exceeds the true motion")
    save_figure(out_dir / "05_pose" / "translation_lever_arm.png")


def draw_note(path: Path, title: str, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, 3.2))
    axis.axis("off")
    axis.set_title(title, loc="left")
    axis.text(0.01, 0.95, "\n".join(lines), va="top", ha="left", family="DejaVu Sans", fontsize=11)
    save_figure(path)


def collect_nerf(track_dir: Path, out_dir: Path) -> dict:
    images = sorted(track_dir.rglob("image_step_*.png"))
    meshes = sorted(track_dir.rglob("*mesh_real_world.obj"))
    clouds = sorted(track_dir.rglob("build_octree_cloud*.ply"))
    copied = []
    dest = out_dir / "06_nerf"
    dest.mkdir(parents=True, exist_ok=True)
    for path in images[-4:]:
        target = dest / path.name
        target.write_bytes(path.read_bytes())
        copied.append(str(target.relative_to(out_dir)))
    shown = None
    cloud = clouds[-1] if clouds else None
    mesh = meshes[-1] if meshes else None
    if cloud is not None or mesh is not None:
        import open3d as o3d

        fig = plt.figure(figsize=(7, 5))
        axis = fig.add_subplot(111, projection="3d")
        if cloud is not None:
            points = np.asarray(o3d.io.read_point_cloud(str(cloud)).points)
            if len(points) > 8000:
                points = points[np.linspace(0, len(points) - 1, 8000).astype(int)]
            axis.scatter(points[:, 0], points[:, 1], points[:, 2], s=1, c=points[:, 2], cmap="viridis")
            shown = cloud.name
        elif mesh is not None:
            import trimesh

            loaded = trimesh.load(mesh, force="mesh")
            points = np.asarray(loaded.vertices)
            if len(points) > 8000:
                points = points[np.linspace(0, len(points) - 1, 8000).astype(int)]
            axis.scatter(points[:, 0], points[:, 1], points[:, 2], s=1, c=points[:, 2], cmap="viridis")
            shown = mesh.name
        axis.set_title(shown or "neural geometry")
        save_figure(dest / "geometry.png")
        copied.append("06_nerf/geometry.png")
    if not copied:
        draw_note(
            dest / "status.png",
            "Neural reconstruction",
            [
                "No SDF image, mesh, or octree cloud was written in this run.",
                "The field starts only after enough keyframes, and it needs kaolin.",
            ],
        )
        copied.append("06_nerf/status.png")
    return {"images": [str(path) for path in images], "meshes": [str(path) for path in meshes], "clouds": [str(path) for path in clouds], "shown": copied}


def write_gallery(out_dir: Path, sections: list[tuple[str, list[Path]]]) -> None:
    parts = [
        "<!DOCTYPE html><meta charset='utf-8'><title>smooth220 steps</title>",
        "<style>body{font-family:sans-serif;margin:24px;background:#f6f4ef;color:#1c1c1c}img{max-width:100%;background:#fff}section{margin:28px 0}h2{margin-bottom:8px}</style>",
    ]
    for title, paths in sections:
        parts.append(f"<section><h2>{title}</h2>")
        for path in paths:
            rel = path.relative_to(out_dir).as_posix()
            parts.append(f"<p><img src='{rel}' alt='{rel}'><br><code>{rel}</code></p>")
        parts.append("</section>")
    (out_dir / "index.html").write_text("\n".join(parts), encoding="utf-8")


def visualize(run_dir: Path, dataset: Path, note: str | None = None) -> Path:
    run_dir = Path(run_dir)
    track_dir = run_dir / "track"
    out_dir = run_dir / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = load_scale(run_dir)
    meters = float(scale["meters_per_unit"])
    ids = frame_ids(track_dir)
    if len(ids) < 2:
        raise RuntimeError(f"Need at least two tracked poses in {track_dir}")

    inputs = [draw_inputs(track_dir, meters, frame_id, out_dir) for frame_id in sample_ids(ids)]
    stats = collect_match_stats(track_dir, ids[1:])
    plot_match_stats(stats, out_dir)
    drawn = []
    wanted = set(sample_ids(ids))
    wanted.add(ids[1])
    for frame_id in ids:
        if frame_id not in wanted:
            continue
        matches = match_index(track_dir, frame_id)
        if not matches:
            continue
        previous = f"{int(frame_id) - 1:06d}"
        neighbor = matches.get(previous) or matches[sorted(matches)[0]]
        neighbor_id = previous if previous in matches else sorted(matches)[0]
        for stage in ("before_ransac", "after_ransac"):
            if stage in neighbor:
                drawn.append(draw_matches(track_dir, frame_id, neighbor_id, stage, neighbor[stage], out_dir))
        for other, stages in sorted(matches.items()):
            if "BA" in stages:
                drawn.append(draw_matches(track_dir, frame_id, other, "BA", stages["BA"], out_dir))
    plot_optimization(track_dir, ids, meters, out_dir)
    keyframes = plot_keyframes(track_dir, ids, out_dir)
    series = pose_series(dataset / "pose_labels.jsonl", track_dir / "ob_in_cam", ids, meters)
    plot_poses(series, out_dir)
    nerf = collect_nerf(track_dir, out_dir)
    draw_note(
        out_dir / "07_reference_frame" / "status.png",
        "Target reference frame",
        [
            "TRFE-Net is not executed.",
            "The paper's authors have not released its code or weights.",
            "This run covers pose tracking and, when kaolin is present, the neural SDF.",
        ],
    )
    first = series["steps"][0]
    diagnosis = {
        "meters_per_unit": meters,
        "frames": ids,
        "inputs": inputs,
        "matches_drawn": drawn,
        "keyframes": keyframes,
        "first_step": first,
        "mean_ER_deg": float(np.mean([step["ER_deg"] for step in series["steps"]])),
        "mean_ET": float(np.mean([step["ET"] for step in series["steps"]])),
        "nerf": {key: nerf[key] for key in ("images", "meshes", "clouds")},
        "note": note,
    }
    (out_dir / "diagnosis.json").write_text(json.dumps(diagnosis, indent=2) + "\n", encoding="utf-8")
    sections = []
    for title, folder in (
        ("1. Input and the LoFTR canvas", "01_inputs"),
        ("2. LoFTR matches before RANSAC", "02_loftr"),
        ("3. RANSAC inliers", "03_ransac"),
        ("4. Pose graph", "04_pose_graph"),
        ("5. Relative pose", "05_pose"),
        ("6. Neural reconstruction", "06_nerf"),
        ("7. Target reference frame", "07_reference_frame"),
    ):
        paths = sorted((out_dir / folder).glob("*.png"))
        if paths:
            sections.append((title, paths))
    write_gallery(out_dir, sections)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--note", default=None)
    args = parser.parse_args(argv)
    out = visualize(args.run, args.dataset, args.note)
    print(f"Wrote {out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
