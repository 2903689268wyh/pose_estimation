"""Pack and track the first 20 smooth220 frames, then write relative-pose metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import (
    DatasetError,
    check_dataset,
    depth_candidates,
    first_existing,
    load_experiment_config,
    mask_candidates,
    png_depth_meters,
    prepare_video,
    read_depth_meters,
    read_manifest,
    read_mask,
    read_pose_labels,
)
from .evaluate import evaluate_files, write_metrics
from .run_smooth220 import run_bundlesdf
from .tracking_config import write_run_configs

DEFAULT_DATASET = Path(
    "/home/sun/Documents/Codex/2026-12-04/new-chat/JUICE_CW_Dataset_20261208_fov5p5_cpu4s/smooth220_rgbd_v1"
)


def summarize_frames(root: Path, frame_end: int) -> dict:
    rows = {row["frame_index"]: row for row in read_pose_labels(root)}
    png_meters = png_depth_meters(read_manifest(root))
    frames = []
    for index in range(frame_end + 1):
        depth_path = first_existing(depth_candidates(root, index, rows[index]))
        mask_path = first_existing(mask_candidates(root, index, rows[index]))
        depth = read_depth_meters(depth_path, png_meters)
        mask = read_mask(mask_path)
        valid = depth[(mask > 0) & (depth > 0)]
        if valid.size == 0:
            raise DatasetError(f"Frame {index} has no positive depth inside the mask")
        frames.append(
            {
                "frame": index,
                "mask_pixels": int((mask > 0).sum()),
                "depth_pixels": int(valid.size),
                "depth_min_m": float(valid.min()),
                "depth_max_m": float(valid.max()),
                "depth_file": depth_path.name,
                "mask_file": mask_path.name,
            }
        )
    return {
        "frames": len(frames),
        "depth_min_m": min(item["depth_min_m"] for item in frames),
        "depth_max_m": max(item["depth_max_m"] for item in frames),
        "mask_pixels_min": min(item["mask_pixels"] for item in frames),
        "mask_pixels_max": max(item["mask_pixels"] for item in frames),
        "first": frames[0],
        "last": frames[-1],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_config = Path(__file__).resolve().parent / "configs" / "smooth220.yaml"
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.frames < 2:
        print("Need at least 2 frames for a relative-pose check", file=sys.stderr)
        return 1

    config = load_experiment_config(args.config)
    dataset = Path(args.dataset)
    frame_end = args.frames - 1
    output_dir = args.output or (Path(__file__).resolve().parent / "outputs" / f"smoke{args.frames}")
    config["dataset_root"] = str(dataset)
    config["output_dir"] = str(output_dir)
    config["frame_start"] = 0
    config["frame_end"] = frame_end
    config["stride"] = 1
    config["use_gui"] = False
    # Twenty frames check that tracking starts and writes poses. The neural
    # field needs kaolin, which is not in this environment yet.
    config["start_nerf_keyframes"] = args.frames + 1

    try:
        report = check_dataset(dataset, 0, frame_end, 1)
        summary = summarize_frames(dataset, frame_end)
    except DatasetError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps({"contract": report, "content": summary}, indent=2))

    try:
        packed = prepare_video(config, dataset, output_dir / "video")
        written = write_run_configs(
            Path(config["bundlesdf_root"]),
            output_dir / "track",
            packed["zfar_tracker_units"],
            int(config.get("image_downscale", 1)),
            int(config.get("debug_level", 2)),
        )
    except DatasetError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(
        f"Packed {packed['frame_count']} frames, meters_per_unit={packed['meters_per_unit']:.6g}, "
        f"zfar={packed['zfar_tracker_units']:.6g}"
    )
    print(f"Tracker config: {written['config_bundletrack']}")
    print(
        "This run tracks poses only. Neural reconstruction is not started, "
        f"because start_nerf_keyframes={config['start_nerf_keyframes']}."
    )

    run_bundlesdf(config, Path(packed["video_dir"]), output_dir / "track")
    pose_dir = output_dir / "track" / "ob_in_cam"
    frame_ids = [f"{index:06d}" for index in range(args.frames)]
    missing = [frame_id for frame_id in frame_ids if not (pose_dir / f"{frame_id}.txt").is_file()]
    if missing:
        print(f"Tracker did not write poses for {', '.join(missing)}", file=sys.stderr)
        return 1
    metrics = evaluate_files(dataset / "pose_labels.jsonl", pose_dir, packed["meters_per_unit"], frame_ids)
    metrics_path = output_dir / "metrics.json"
    write_metrics(metrics_path, metrics)
    print(
        f"ER={metrics['ER_rad']:.6g} rad  ET={metrics['ET']:.6g}  EP={metrics['EP']:.6g}  "
        f"steps={metrics['count']}  wrote {metrics_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
