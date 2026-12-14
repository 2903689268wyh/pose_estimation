"""Write BundleSDF yaml for a scaled smooth220 run without editing the BundleSDF tree."""

from __future__ import annotations

from pathlib import Path

import math

import yaml

from .dataset import DatasetError

# Tabletop defaults that the scale conversion is designed to keep unchanged.
STOCK_NEIGHBOR_TRANSLATION = 0.02
STOCK_TRUNCATION = 0.01


def write_run_configs(bundlesdf_root: Path, track_dir: Path, zfar: float, image_downscale: int, debug_level: int) -> dict:
    root = Path(bundlesdf_root)
    track_source = root / "BundleTrack" / "config_ho3d.yml"
    nerf_source = root / "config.yml"
    if not track_source.is_file() or not nerf_source.is_file():
        raise DatasetError(f"BundleSDF configs not found under {root}")

    track = yaml.safe_load(track_source.read_text(encoding="utf-8"))
    nerf = yaml.safe_load(nerf_source.read_text(encoding="utf-8"))
    neighbor = float(track["feature_corres"]["max_dist_neighbor"])
    ransac_translation = float(track["ransac"]["max_trans_neighbor"])
    truncation = float(nerf["trunc"])
    if not math.isclose(neighbor, STOCK_NEIGHBOR_TRANSLATION) or not math.isclose(ransac_translation, STOCK_NEIGHBOR_TRANSLATION):
        raise DatasetError("BundleSDF neighbor translation thresholds are no longer 0.02; refusing to silently retune them")
    if not math.isclose(truncation, STOCK_TRUNCATION):
        raise DatasetError("BundleSDF SDF truncation is no longer 0.01; refusing to silently retune it")

    track_dir = Path(track_dir)
    track_dir.mkdir(parents=True, exist_ok=True)
    track["debug_dir"] = str(track_dir) + "/"
    track["SPDLOG"] = int(debug_level)
    track["depth_processing"]["zfar"] = float(zfar)
    track["bundle"]["image_downscale"] = [int(image_downscale)]
    track["erode_mask"] = 0

    nerf_dir = track_dir / "nerf_with_bundletrack_online"
    nerf_dir.mkdir(parents=True, exist_ok=True)
    nerf["continual"] = True
    nerf["far"] = float(zfar)
    nerf["datadir"] = str(nerf_dir)
    nerf["save_dir"] = str(nerf_dir)
    nerf["expname"] = "nerf_with_bundletrack_online"
    nerf["notes"] = "smooth220 scaled into BundleSDF tracker units"

    track_path = track_dir / "config_bundletrack.yml"
    nerf_path = track_dir / "config_nerf.yml"
    track_path.write_text(yaml.safe_dump(track, sort_keys=False), encoding="utf-8")
    nerf_path.write_text(yaml.safe_dump(nerf, sort_keys=False), encoding="utf-8")
    return {
        "config_bundletrack": str(track_path),
        "config_nerf": str(nerf_path),
        "zfar": float(zfar),
        "image_downscale": [int(image_downscale)],
        "max_dist_neighbor": neighbor,
        "max_trans_neighbor": ransac_translation,
        "trunc": truncation,
    }
