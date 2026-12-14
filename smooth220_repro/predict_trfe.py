"""Predict one target reference frame for the finished 200-frame track.

The memory-pool keyframes are back-projected into the first-frame object frame,
which is the sensor reference frame. The December 10 fine-tuned weights then
classify that cloud and regress its forward and up axes. This does not modify
the tracked poses and does not use the GPU.

    source smooth220_repro/env.sh
    CUDA_VISIBLE_DEVICES= python -m smooth220_repro.predict_trfe
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from matplotlib import font_manager

from smooth220_repro.png_io import read_png
from smooth220_repro.visualize_run import load_scale
from trfe.finetune_spacecraft import SpacecraftTRFE

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUN = ROOT / "smooth220_repro" / "outputs" / "full200"
DEFAULT_WEIGHTS = ROOT / "trfe" / "outputs" / "finetune_spacecraft" / "best.pt"
POINT_COUNT = 2048
AXIS_COLORS = {"前向": "#d62728", "向上": "#2ca02c", "侧向": "#1f77b4"}


def configure_font() -> None:
    path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if path.is_file():
        font_manager.fontManager.addfont(str(path))
        plt.rcParams["font.family"] = "Noto Sans CJK SC"
    plt.rcParams["axes.unicode_minus"] = False


def load_keyframes(track_dir: Path) -> list[tuple[str, np.ndarray]]:
    latest = sorted(path.parent.name for path in track_dir.glob("*/keyframes.yml"))[-1]
    document = yaml.safe_load((track_dir / latest / "keyframes.yml").read_text(encoding="utf-8"))
    frames = []
    for name, payload in document.items():
        frame_id = name.split("_", 1)[1]
        pose = np.asarray(payload["cam_in_ob"], dtype=np.float64).reshape(4, 4)
        frames.append((frame_id, pose))
    return frames


def view_cloud(track_dir: Path, frame_id: str, pose: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    depth = read_png(track_dir / "depth" / f"{frame_id}.png").astype(np.float64) / 1000.0
    mask = read_png(track_dir / "mask" / f"{frame_id}.png")
    if mask.ndim == 3:
        mask = mask[..., 0]
    valid = (mask > 0) & (depth > 0.05)
    height, width = depth.shape
    vs, us = np.indices((height, width))
    z = depth
    x = (us - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (vs - intrinsics[1, 2]) * z / intrinsics[1, 1]
    points_cam = np.stack([x, y, z], axis=-1)

    padded = np.pad(valid, 1, constant_values=False)
    neighbors = (
        padded[1:-1, 2:]
        & padded[1:-1, :-2]
        & padded[2:, 1:-1]
        & padded[:-2, 1:-1]
        & valid
    )
    tangent_u = points_cam[:, 2:, :] - points_cam[:, :-2, :]
    tangent_v = points_cam[2:, :, :] - points_cam[:-2, :, :]
    normal_cam = np.cross(tangent_u[1:-1, :, :], tangent_v[:, 1:-1, :])
    normal_valid = neighbors[1:-1, 1:-1]
    lengths = np.linalg.norm(normal_cam, axis=-1)
    normal_valid &= lengths > 1e-8
    normal_cam = normal_cam / np.clip(lengths[..., None], 1e-8, None)
    normal_cam *= -1.0

    rotation = pose[:3, :3]
    chosen = np.flatnonzero(normal_valid.reshape(-1))
    points = points_cam[1:-1, 1:-1].reshape(-1, 3)[chosen]
    normals = normal_cam.reshape(-1, 3)[chosen]
    points = (pose[:3, :3] @ points.T).T + pose[:3, 3]
    normals = (rotation @ normals.T).T
    normals /= np.clip(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8, None)
    return points.astype(np.float32), normals.astype(np.float32)


def normalize_cloud(points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    center = points.mean(axis=0)
    shifted = points - center
    radius = float(np.linalg.norm(shifted, axis=1).max())
    if radius <= 1e-8:
        raise RuntimeError("Merged cloud has zero radius")
    cloud = np.concatenate([shifted / radius, normals], axis=1).astype(np.float32)
    return cloud, center.astype(np.float64), radius


def predict(weights: Path, cloud: np.ndarray) -> dict:
    saved = torch.load(weights, map_location="cpu", weights_only=False)
    config = saved["config"]
    classes = list(saved["shape_classes"])
    model = SpacecraftTRFE(classes, config["neighbors"], config["local_channels"], config["global_channels"])
    model.encoder.load_state_dict(saved["encoder"])
    model.classifier.load_state_dict(saved["classifier"])
    model.regressors.load_state_dict(saved["regressors"])
    model.eval()
    sample = torch.from_numpy(cloud).unsqueeze(0)
    with torch.no_grad():
        features = model.encoder(sample)
        probabilities = torch.softmax(model.classifier(features), dim=-1)[0]
        class_index = int(torch.argmax(probabilities).item())
        name = classes[class_index]
        rotation, forward, up = model.regressors[name](features)
    matrix = rotation[0].numpy()
    return {
        "checkpoint": str(weights),
        "epoch": int(saved["epoch"]),
        "shape_class": name,
        "class_probability": {label: float(probabilities[index]) for index, label in enumerate(classes)},
        "forward": forward[0].numpy().astype(float).tolist(),
        "up": up[0].numpy().astype(float).tolist(),
        "rotation_srf_to_trf": matrix.astype(float).tolist(),
        "determinant": float(np.linalg.det(matrix)),
    }


def draw_axes(axis, origin: np.ndarray, rotation: np.ndarray, length: float) -> None:
    labels = ("前向", "向上", "侧向")
    for index, label in enumerate(labels):
        direction = rotation[:, index] * length
        axis.quiver(
            origin[0], origin[1], origin[2],
            direction[0], direction[1], direction[2],
            color=AXIS_COLORS[label], linewidth=2, arrow_length_ratio=0.15,
        )


def save_figures(run_dir: Path, cloud: np.ndarray, center: np.ndarray, radius: float, prediction: dict, frames: list[tuple[str, np.ndarray]], intrinsics: np.ndarray) -> list[Path]:
    track_dir = run_dir / "track"
    out_dir = run_dir / "trfe"
    out_dir.mkdir(parents=True, exist_ok=True)
    rotation = np.asarray(prediction["rotation_srf_to_trf"], dtype=np.float64)
    shown = cloud[:, :3] * radius
    figure = plt.figure(figsize=(8, 7))
    axis = figure.add_subplot(111, projection="3d")
    step = max(len(shown) // 4000, 1)
    sample = shown[::step]
    axis.scatter(sample[:, 0], sample[:, 1], sample[:, 2], s=4, c=sample[:, 2], cmap="viridis", depthshade=False)
    draw_axes(axis, np.zeros(3), rotation, 0.85)
    axis.set_xlabel("X 传感器参考系")
    axis.set_ylabel("Y")
    axis.set_zlabel("Z")
    axis.set_title(f"{prediction['shape_class']}  概率 {prediction['class_probability'][prediction['shape_class']]:.2f}")
    limits = np.array([axis.get_xlim3d(), axis.get_ylim3d(), axis.get_zlim3d()])
    middle = limits.mean(axis=1)
    span = 0.5 * np.max(limits[:, 1] - limits[:, 0])
    axis.set_xlim(middle[0] - span, middle[0] + span)
    axis.set_ylim(middle[1] - span, middle[1] + span)
    axis.set_zlim(middle[2] - span, middle[2] + span)
    cloud_path = out_dir / "cloud_axes.png"
    figure.tight_layout()
    figure.savefig(cloud_path, dpi=140)
    plt.close(figure)

    overlays = []
    for frame_id, pose in (frames[0], frames[-1]):
        color = read_png(track_dir / "color" / f"{frame_id}.png")
        if color.ndim == 2:
            color = np.repeat(color[..., None], 3, axis=2)
        color = color[..., :3]
        camera_from_object = np.linalg.inv(pose)
        origin = center
        length = 0.55 * radius
        figure, axis = plt.subplots(figsize=(7, 7))
        axis.imshow(color)
        drawn = []
        for index, label in enumerate(("前向", "向上", "侧向")):
            endpoint = origin + rotation[:, index] * length
            pixels = []
            for point in (origin, endpoint):
                camera_point = camera_from_object[:3, :3] @ point + camera_from_object[:3, 3]
                pixel = intrinsics @ camera_point
                pixels.append(pixel[:2] / pixel[2])
            drawn.append(pixels)
            axis.annotate(
                "",
                xy=pixels[1],
                xytext=pixels[0],
                arrowprops={"arrowstyle": "->", "color": AXIS_COLORS[label], "lw": 2.5},
            )
            axis.text(pixels[1][0] + 6, pixels[1][1], label, color=AXIS_COLORS[label], fontsize=12)
        center_px = drawn[0][0]
        span = 90
        axis.set_xlim(center_px[0] - span, center_px[0] + span)
        axis.set_ylim(center_px[1] + span, center_px[1] - span)
        axis.set_title(f"帧 {frame_id}")
        axis.set_axis_off()
        path = out_dir / f"overlay_{frame_id}.png"
        figure.tight_layout()
        figure.savefig(path, dpi=140)
        plt.close(figure)
        overlays.append(path)
    return [cloud_path, *overlays]


def publish_gallery(run_dir: Path, images: list[Path], summary: list[str]) -> None:
    viz = run_dir / "viz" / "07_reference_frame"
    viz.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9, 3.4))
    axis.axis("off")
    axis.set_title("目标参考系", loc="left")
    axis.text(0.01, 0.95, "\n".join(summary), va="top", ha="left", fontsize=12)
    figure.savefig(viz / "status.png", dpi=140)
    plt.close(figure)
    copied = [viz / "status.png"]
    for image in images:
        destination = viz / image.name
        destination.write_bytes(image.read_bytes())
        copied.append(destination)
    index = run_dir / "viz" / "index.html"
    if not index.is_file():
        return
    html = index.read_text(encoding="utf-8")
    block = ["<section><h2>7. Target reference frame</h2>"]
    for path in copied:
        rel = path.relative_to(run_dir / "viz").as_posix()
        block.append(f"<p><img src='{rel}' alt='{rel}'><br><code>{rel}</code></p>")
    block.append("</section>")
    start = html.find("<section><h2>7. Target reference frame</h2>")
    end = html.find("</section>", start)
    if start >= 0 and end > start:
        html = html[:start] + "\n".join(block) + html[end + len("</section>") :]
        index.write_text(html, encoding="utf-8")


def main() -> None:
    configure_font()
    run_dir = DEFAULT_RUN
    track_dir = run_dir / "track"
    meters = float(load_scale(run_dir)["meters_per_unit"])
    intrinsics = np.loadtxt(track_dir / "cam_K.txt")
    frames = load_keyframes(track_dir)
    pieces = []
    counts = {}
    for frame_id, pose in frames:
        points, normals = view_cloud(track_dir, frame_id, pose, intrinsics)
        pieces.append((points, normals))
        counts[frame_id] = int(len(points))
    points = np.concatenate([item[0] for item in pieces], axis=0)
    normals = np.concatenate([item[1] for item in pieces], axis=0)
    rng = np.random.default_rng(2025)
    chosen = rng.choice(len(points), POINT_COUNT, replace=len(points) < POINT_COUNT)
    cloud, center, radius = normalize_cloud(points[chosen], normals[chosen])
    prediction = predict(DEFAULT_WEIGHTS, cloud)
    extent = (points.max(axis=0) - points.min(axis=0)) * meters
    result = {
        **prediction,
        "frames": [frame_id for frame_id, _ in frames],
        "points_per_frame": counts,
        "sampled_points": POINT_COUNT,
        "centroid_tracker_units": center.tolist(),
        "radius_m": radius * meters,
        "extent_m": extent.astype(float).tolist(),
        "device": "cpu",
    }
    out_dir = run_dir / "trfe"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "cloud.npz", points=cloud, centroid=center, radius=radius)
    images = save_figures(run_dir, cloud, center, radius, prediction, frames, intrinsics)
    summary = [
        f"权重：微调第 {prediction['epoch']} 轮，CPU 推理。",
        f"形状类：{prediction['shape_class']}（{prediction['class_probability'][prediction['shape_class']]:.2f}）。",
        "红箭头是前向，绿箭头是向上，蓝箭头是侧向。",
        "坐标系仍是第一帧的传感器参考系。跟踪位姿没有改写。",
        f"合并点云半径 {radius * meters:.2f} m，三轴范围 {[round(float(value), 2) for value in extent]} m。",
    ]
    result["summary"] = summary
    (out_dir / "prediction.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    publish_gallery(run_dir, images, summary)
    print(json.dumps({key: result[key] for key in ("epoch", "shape_class", "class_probability", "forward", "up", "radius_m", "extent_m", "frames")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
