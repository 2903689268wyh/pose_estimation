"""Run pose tracking and neural reconstruction on the first 200 smooth220 frames.

The script then writes one image for each stored step under ``<output>/viz``.
Neural reconstruction uses BundleSDF's SDF field and needs a working kaolin import
that can build an octree on this GPU. TRFE-Net has no public implementation here,
so it is recorded as not executed.

    bash smooth220_repro/run_full200.sh
    bash smooth220_repro/run_full200.sh --track-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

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
from .visualize_run import visualize

DEFAULT_DATASET = Path(
    "/home/sun/Documents/Codex/2026-12-04/new-chat/JUICE_CW_Dataset_20261208_fov5p5_cpu4s/smooth220_rgbd_v1"
)
KAOLIN_INSTALL = (
    "pip install 'kaolin==0.18.0' "
    "-f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.7.0_cu128.html"
)


def kaolin_failure() -> str | None:
    try:
        import kaolin
        import torch
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    if not torch.cuda.is_available():
        return "torch.cuda.is_available() is false"
    try:
        points = torch.rand(8, 3, device="cuda")
        kaolin.ops.spc.quantize_points(points.contiguous(), level=4)
    except Exception as exc:
        return f"kaolin {getattr(kaolin, '__version__', '?')} cannot build an octree on this GPU: {type(exc).__name__}: {exc}"
    return None


def enable_nerf_snapshots(path: Path) -> None:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["i_print"] = 50
    config["i_img"] = 100
    config["i_mesh"] = 250
    config["i_pose"] = 100
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def summarize_frames(root: Path, frame_end: int) -> dict:
    rows = {row["frame_index"]: row for row in read_pose_labels(root)}
    png_meters = png_depth_meters(read_manifest(root))
    frames = []
    for index in range(frame_end + 1):
        depth = read_depth_meters(first_existing(depth_candidates(root, index, rows[index])), png_meters)
        mask = read_mask(first_existing(mask_candidates(root, index, rows[index])))
        valid = depth[(mask > 0) & (depth > 0)]
        if valid.size == 0:
            raise DatasetError(f"Frame {index} has no positive depth inside the mask")
        frames.append(
            {
                "frame": index,
                "mask_pixels": int((mask > 0).sum()),
                "depth_min_m": float(valid.min()),
                "depth_max_m": float(valid.max()),
            }
        )
    return {
        "frames": len(frames),
        "depth_min_m": min(item["depth_min_m"] for item in frames),
        "depth_max_m": max(item["depth_max_m"] for item in frames),
        "first": frames[0],
        "last": frames[-1],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_config = Path(__file__).resolve().parent / "configs" / "smooth220.yaml"
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start-nerf-keyframes", type=int, default=2)
    parser.add_argument("--track-only", action="store_true", help="Track and visualize, and do not start the SDF field")
    parser.add_argument("--visualize-only", action="store_true", help="Only draw viz/ from an existing output directory")
    args = parser.parse_args(argv)
    if args.frames < 2:
        print("Need at least 2 frames", file=sys.stderr)
        return 1

    dataset = Path(args.dataset)
    output_dir = args.output or (Path(__file__).resolve().parent / "outputs" / f"full{args.frames}")
    if args.visualize_only:
        note = "Visualization only; the tracker was not started by this invocation."
        visualize(output_dir, dataset, note)
        print(f"Wrote {output_dir / 'viz' / 'index.html'}")
        return 0

    failure = None if args.track_only else kaolin_failure()
    if failure:
        print(failure, file=sys.stderr)
        print(f"Install the matching wheel before the 200-frame reconstruction run: {KAOLIN_INSTALL}", file=sys.stderr)
        print("Pose tracking without the field is: bash smooth220_repro/run_full200.sh --track-only", file=sys.stderr)
        return 2

    config = load_experiment_config(args.config)
    frame_end = args.frames - 1
    config["dataset_root"] = str(dataset)
    config["output_dir"] = str(output_dir)
    config["frame_start"] = 0
    config["frame_end"] = frame_end
    config["stride"] = 1
    config["use_gui"] = False
    config["debug_level"] = 2
    if args.track_only:
        config["start_nerf_keyframes"] = args.frames + 1
    else:
        config["start_nerf_keyframes"] = args.start_nerf_keyframes

    try:
        report = check_dataset(dataset, 0, frame_end, 1)
        summary = summarize_frames(dataset, frame_end)
        packed = prepare_video(config, dataset, output_dir / "video")
        written = write_run_configs(
            Path(config["bundlesdf_root"]),
            output_dir / "track",
            packed["zfar_tracker_units"],
            int(config.get("image_downscale", 1)),
            int(config["debug_level"]),
        )
    except DatasetError as exc:
        print(exc, file=sys.stderr)
        return 1
    if not args.track_only:
        enable_nerf_snapshots(Path(written["config_nerf"]))
    print(json.dumps({"contract": report, "content": summary}, indent=2))
    print(
        f"Packed {packed['frame_count']} frames, meters_per_unit={packed['meters_per_unit']:.6g}, "
        f"zfar={packed['zfar_tracker_units']:.6g}, start_nerf_keyframes={config['start_nerf_keyframes']}"
    )
    run_bundlesdf(config, Path(packed["video_dir"]), output_dir / "track")
    pose_dir = output_dir / "track" / "ob_in_cam"
    frame_list = [f"{index:06d}" for index in range(args.frames)]
    missing = [frame_id for frame_id in frame_list if not (pose_dir / f"{frame_id}.txt").is_file()]
    if missing:
        print(f"Tracker did not write poses for {', '.join(missing[:12])}", file=sys.stderr)
        return 1
    metrics = evaluate_files(dataset / "pose_labels.jsonl", pose_dir, packed["meters_per_unit"], frame_list)
    write_metrics(output_dir / "metrics.json", metrics)
    note = (
        "Tracking only. The SDF field was not started."
        if args.track_only
        else f"SDF field starts after {config['start_nerf_keyframes']} keyframes. TRFE-Net is not executed."
    )
    visualize(output_dir, dataset, note)
    print(
        f"ER={metrics['ER_rad']:.6g} rad  ET={metrics['ET']:.6g}  EP={metrics['EP']:.6g}  "
        f"steps={metrics['count']}  viz={output_dir / 'viz' / 'index.html'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
