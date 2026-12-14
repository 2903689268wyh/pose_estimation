"""Pack smooth220 and, when requested, run BundleSDF pose tracking."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .dataset import DatasetError, load_experiment_config, prepare_video
from .tracking_config import write_run_configs


def run_bundlesdf(config: dict, video_dir: Path, track_dir: Path) -> None:
    bundlesdf_root = Path(config["bundlesdf_root"]).resolve()
    sys.path.insert(0, str(bundlesdf_root))
    from BundleTrack.scripts.data_reader import YcbineoatReader
    from bundlesdf import BundleSdf, set_seed

    set_seed(0)
    tracker = BundleSdf(
        cfg_track_dir=str(track_dir / "config_bundletrack.yml"),
        cfg_nerf_dir=str(track_dir / "config_nerf.yml"),
        start_nerf_keyframes=int(config.get("start_nerf_keyframes", 5)),
        use_gui=bool(config.get("use_gui", False)),
    )
    reader = YcbineoatReader(video_dir=str(video_dir), downscale=1)
    for index in range(len(reader)):
        color = reader.get_color(index)
        depth = reader.get_depth(index)
        mask = reader.get_mask(index)
        tracker.run(
            color,
            depth,
            reader.K.copy(),
            reader.id_strs[index],
            mask=mask,
            occ_mask=None,
            pose_in_model=np.eye(4),
        )
    tracker.on_finish()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_config = Path(__file__).resolve().parent / "configs" / "smooth220.yaml"
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--dataset", type=Path, help="Override dataset_root")
    parser.add_argument("--run", action="store_true", help="Launch BundleSDF after packing")
    args = parser.parse_args(argv)
    config = load_experiment_config(args.config)
    output_dir = Path(config["output_dir"])
    try:
        packed = prepare_video(config, args.dataset, output_dir / "video")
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
        f"Packed {packed['frame_count']} frames to {packed['video_dir']} "
        f"with meters_per_unit={packed['meters_per_unit']:.6g} and zfar={packed['zfar_tracker_units']:.6g}"
    )
    print(f"Tracker config: {written['config_bundletrack']}")
    if args.run:
        run_bundlesdf(config, Path(packed["video_dir"]), output_dir / "track")
        print(f"Tracking finished in {output_dir / 'track'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
