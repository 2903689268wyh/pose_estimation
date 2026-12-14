"""Synthetic pack, config, and metric check. This is not a smooth220 result."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import yaml

from .dataset import DatasetError, check_dataset, prepare_video
from .evaluate import evaluate_files, evaluate_sequence, relative_camera_motion, rotation_angle, scale_translation, write_metrics
from .png_io import read_png
from .tracking_config import write_run_configs

ROOT = Path(__file__).resolve().parent
BUNDLES_DF = Path("/home/sun/Desktop/wuyuhang/BundleSDF")
OUT = ROOT / "outputs" / "dry_run"
ALPHA = 0.2
TRANSLATION_ERROR_M = 0.5


def rotation_z(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    pose = np.eye(4)
    pose[0, 0] = cosine
    pose[0, 1] = -sine
    pose[1, 0] = sine
    pose[1, 1] = cosine
    return pose


def make_pose(angle: float, translation: np.ndarray) -> np.ndarray:
    pose = rotation_z(angle)
    pose[:3, 3] = translation
    return pose


def write_dataset(root: Path) -> list[np.ndarray]:
    if root.exists():
        shutil.rmtree(root)
    frames = root / "frames"
    masks = root / "masks"
    depth_dir = root / DEPTH_DIR
    frames.mkdir(parents=True)
    masks.mkdir()
    depth_dir.mkdir()

    from .png_io import write_png

    gt = [
        make_pose(0.0, np.array([0.0, 0.0, 200.0])),
        make_pose(0.3, np.array([0.0, 0.0, 190.0])),
        make_pose(0.4, np.array([3.0, 4.0, 180.0])),
    ]
    depths = (300.0, 250.02, 80.0)
    labels = []
    for index, (pose, depth_m) in enumerate(zip(gt, depths)):
        color = np.zeros((32, 48, 3), dtype=np.uint8)
        color[:, :, 1] = 40 + index
        write_png(frames / f"frame_{index:06d}.png", color)
        mask = np.zeros((32, 48), dtype=np.uint8)
        mask[8:24, 12:36] = 255
        write_png(masks / f"mask_{index + 1:04d}.png", mask)
        depth = np.zeros((32, 48), dtype=np.uint16)
        depth[8:24, 12:36] = np.uint16(np.rint(depth_m / 0.005))
        write_png(depth_dir / f"depth_{index:06d}.png", depth)
        labels.append(
            {
                "frame_index": index,
                "image": f"frames/frame_{index:06d}.png",
                "mask": f"masks/mask_{index + 1:04d}.png",
                "depth": f"{DEPTH_DIR}/depth_{index:06d}.png",
                "target_to_camera_opencv": pose.tolist(),
            }
        )
    (root / "pose_labels.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in labels),
        encoding="utf-8",
    )
    manifest = {
        "camera": {
            "resolution_px": [48, 32],
            "K": [[100.0, 0.0, 24.0], [0.0, 100.0, 16.0], [0.0, 0.0, 1.0]],
        },
        "derived_data": {"depth_png_meters_per_unit": 0.005},
    }
    (root / "render_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return gt


DEPTH_DIR = "depth_png_5mm"


def tracker_pose(metric_pose: np.ndarray, meters_per_unit: float) -> np.ndarray:
    pose = metric_pose.copy()
    pose[:3, 3] /= meters_per_unit
    return pose


def main() -> None:
    dataset = OUT / "synthetic"
    gt = write_dataset(dataset)
    config = {
        "dataset_root": str(dataset),
        "bundlesdf_root": str(BUNDLES_DF),
        "output_dir": str(OUT / "run"),
        "frame_start": 0,
        "frame_end": None,
        "stride": 1,
        "meters_per_unit": None,
        "target_max_depth_units": 3.0,
        "zfar_margin_units": 1.0,
        "image_downscale": 1,
        "debug_level": 2,
    }
    packed = prepare_video(config, dataset, OUT / "run" / "video")
    written = write_run_configs(
        BUNDLES_DF,
        OUT / "run" / "track",
        packed["zfar_tracker_units"],
        1,
        2,
    )
    meters_per_unit = packed["meters_per_unit"]
    if not np.isclose(meters_per_unit, 100.0):
        raise SystemExit(f"Expected meters_per_unit 100, got {meters_per_unit}")
    if not np.isclose(packed["zfar_tracker_units"], 4.0):
        raise SystemExit(f"Expected zfar 4, got {packed['zfar_tracker_units']}")

    track_cfg = yaml.safe_load(Path(written["config_bundletrack"]).read_text(encoding="utf-8"))
    nerf_cfg = yaml.safe_load(Path(written["config_nerf"]).read_text(encoding="utf-8"))
    if track_cfg["bundle"]["image_downscale"] != [1]:
        raise SystemExit(f"image_downscale was retuned: {track_cfg['bundle']['image_downscale']}")
    if track_cfg["feature_corres"]["max_dist_neighbor"] != 0.02:
        raise SystemExit("neighbor threshold changed")
    if track_cfg["ransac"]["max_trans_neighbor"] != 0.02:
        raise SystemExit("ransac translation threshold changed")
    if nerf_cfg["trunc"] != 0.01 or nerf_cfg["trunc_start"] != 0.01:
        raise SystemExit("SDF truncation changed")
    if not np.isclose(nerf_cfg["far"], 4.0) or not np.isclose(track_cfg["depth_processing"]["zfar"], 4.0):
        raise SystemExit("zfar was not written through to both configs")

    intrinsics = np.loadtxt(OUT / "run" / "video" / "cam_K.txt")
    if not np.allclose(intrinsics, [[100, 0, 24], [0, 100, 16], [0, 0, 1]]):
        raise SystemExit("cam_K.txt does not match the manifest")
    depth_png = read_png(OUT / "run" / "video" / "depth" / "000001.png")
    restored = depth_png.astype(np.float64) / 1000.0 * meters_per_unit
    valid = depth_png > 0
    if np.max(np.abs(restored[valid] - 250.02)) > 0.5 * meters_per_unit / 1000.0 + 1e-6:
        raise SystemExit(f"Depth roundtrip error {np.max(np.abs(restored[valid] - 250.02))}")
    exact = read_png(OUT / "run" / "video" / "depth" / "000000.png").astype(np.float64) / 1000.0 * meters_per_unit
    if not np.allclose(exact[exact > 0], 300.0):
        raise SystemExit("Exact 300 m depth did not survive scaling")

    identity = evaluate_sequence(gt, [tracker_pose(pose, meters_per_unit) for pose in gt], meters_per_unit)
    if identity["ER_rad"] > 1e-8 or identity["ET"] > 1e-8:
        raise SystemExit(f"Scale roundtrip should have zero relative error, got {identity}")

    gt_motion = relative_camera_motion(gt[0], gt[1])
    rotated = gt_motion.copy()
    rotated[:3, :3] = gt_motion[:3, :3] @ rotation_z(ALPHA)[:3, :3]
    rotation_case = evaluate_sequence(
        [gt[0], gt[1]],
        [tracker_pose(gt[0], meters_per_unit), tracker_pose(rotated @ gt[0], meters_per_unit)],
        meters_per_unit,
    )
    if abs(rotation_case["steps"][0]["ER"] - ALPHA) > 1e-8 or rotation_case["steps"][0]["ET"] > 1e-8:
        raise SystemExit(f"Rotation error does not match {ALPHA}: {rotation_case['steps'][0]}")

    shifted = gt_motion.copy()
    shifted[:3, 3] = gt_motion[:3, 3] + np.array([TRANSLATION_ERROR_M, 0.0, 0.0])
    translation_case = evaluate_sequence(
        [gt[0], gt[1]],
        [tracker_pose(gt[0], meters_per_unit), tracker_pose(shifted @ gt[0], meters_per_unit)],
        meters_per_unit,
    )
    expected_et = TRANSLATION_ERROR_M / float(np.linalg.norm(gt_motion[:3, 3]))
    if translation_case["steps"][0]["ER"] > 1e-8 or abs(translation_case["steps"][0]["ET"] - expected_et) > 1e-8:
        raise SystemExit(f"Translation error mismatch: {translation_case['steps'][0]}, expected ET {expected_et}")

    pose_dir = OUT / "run" / "ob_in_cam"
    pose_dir.mkdir(parents=True, exist_ok=True)
    for index, pose in enumerate(tracker_pose(item, meters_per_unit) for item in gt):
        np.savetxt(pose_dir / f"{index:06d}.txt", pose)
    metrics = evaluate_files(dataset / "pose_labels.jsonl", pose_dir, meters_per_unit)
    write_metrics(OUT / "run" / "metrics.json", metrics)
    if metrics["ER_rad"] > 1e-8 or metrics["ET"] > 1e-8:
        raise SystemExit(f"File roundtrip should have zero relative error, got {metrics}")
    if abs(metrics["EP"] - (metrics["ER_rad"] + metrics["ET"])) > 1e-12:
        raise SystemExit("EP is not mean(ER) + mean(ET)")

    broken = OUT / "broken"
    if broken.exists():
        shutil.rmtree(broken)
    shutil.copytree(dataset, broken)
    (broken / "masks" / "mask_0002.png").unlink()
    try:
        check_dataset(broken)
    except DatasetError as exc:
        if "missing mask" not in str(exc):
            raise SystemExit(f"Incomplete dataset reported the wrong gap: {exc}")
    else:
        raise SystemExit("Incomplete dataset was accepted")

    roundtrip_pose = scale_translation(tracker_pose(gt[1], meters_per_unit), meters_per_unit)
    if not np.allclose(roundtrip_pose, gt[1]):
        raise SystemExit("Pose translation did not round-trip through meters_per_unit")
    if rotation_angle(relative_camera_motion(gt[1], roundtrip_pose)) > 1e-8:
        raise SystemExit("Scale roundtrip invented a rotation")

    print(json.dumps({"meters_per_unit": meters_per_unit, "metrics": metrics, "configs": written}, indent=2))
    print("dry-run ok")


if __name__ == "__main__":
    main()
