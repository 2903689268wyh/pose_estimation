"""Read a smooth220 render directory and pack it for BundleSDF.

BundleSDF's reader divides a uint16 depth PNG by 1000. Packed depth is therefore
millimeters in tracker units:

    tracker_units = metric_meters / meters_per_unit
    png_value = round(tracker_units * 1000)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import yaml

from .png_io import read_png, write_png

DEPTH_FAR_M = 5000.0
DEPTH_PNG_NAME = "depth_png_5mm"
DEFAULT_PNG_METERS = 0.005


class DatasetError(RuntimeError):
    """The dataset does not satisfy the experiment contract."""


def load_experiment_config(path: Path) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise DatasetError(f"Experiment config must be a mapping: {path}")
    return config


def read_manifest(root: Path) -> dict:
    path = root / "render_manifest.json"
    if not path.is_file():
        raise DatasetError(f"Missing render_manifest.json in {root}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    camera = manifest.get("camera") or {}
    intrinsics = camera.get("K")
    if intrinsics is None:
        raise DatasetError("render_manifest.json has no camera.K")
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise DatasetError("camera.K must be a finite 3x3 matrix")
    return manifest


def read_pose_labels(root: Path) -> list[dict]:
    path = root / "pose_labels.jsonl"
    if not path.is_file():
        raise DatasetError(f"Missing pose_labels.jsonl in {root}")
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "frame_index" not in row or "target_to_camera_opencv" not in row:
            raise DatasetError(f"pose_labels.jsonl line {line_number} lacks frame_index or target_to_camera_opencv")
        pose = np.asarray(row["target_to_camera_opencv"], dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise DatasetError(f"Invalid target_to_camera_opencv at frame {row['frame_index']}")
        row["frame_index"] = int(row["frame_index"])
        rows.append(row)
    if not rows:
        raise DatasetError(f"No poses in {path}")
    return rows


def selected_indices(rows: list[dict], frame_start: int, frame_end: int | None, stride: int) -> list[int]:
    if stride < 1:
        raise DatasetError("stride must be positive")
    available = sorted(row["frame_index"] for row in rows)
    end = available[-1] if frame_end is None else int(frame_end)
    start = int(frame_start)
    if start > end:
        raise DatasetError(f"Empty frame interval {start}..{end}")
    wanted = list(range(start, end + 1, stride))
    missing = [index for index in wanted if index not in set(available)]
    if missing:
        preview = ", ".join(str(index) for index in missing[:12])
        suffix = "" if len(missing) <= 12 else f" ... ({len(missing)} missing)"
        raise DatasetError(f"pose_labels.jsonl has no entry for frame {preview}{suffix}")
    return wanted


def pose_matrix(row: dict) -> np.ndarray:
    return np.asarray(row["target_to_camera_opencv"], dtype=np.float64)


def rgb_path(root: Path, index: int) -> Path:
    return root / "frames" / f"frame_{index:06d}.png"


def depth_candidates(root: Path, index: int, row: dict | None = None) -> list[Path]:
    # Prefer the 5 mm PNG. It matches the EXR audit and does not need OpenEXR.
    paths = [
        root / DEPTH_PNG_NAME / f"depth_{index:06d}.png",
        root / "depth_exr" / f"depth_{index:06d}_.exr",
        root / "depth_exr" / f"depth_{index:06d}.exr",
    ]
    if row and row.get("depth"):
        labeled = root / str(row["depth"])
        if labeled not in paths:
            paths.append(labeled)
    return paths


def mask_candidates(root: Path, index: int, row: dict | None = None) -> list[Path]:
    paths = [
        root / "mask_png" / f"mask_{index:06d}.png",
        root / "masks" / f"mask_{index:06d}.png",
        root / "masks" / f"mask_{index + 1:04d}.png",
    ]
    if row and row.get("mask"):
        labeled = root / str(row["mask"])
        if labeled not in paths:
            paths.append(labeled)
    return paths


def first_existing(paths: list[Path]) -> Path | None:
    return next((path for path in paths if path.is_file()), None)


def png_depth_meters(manifest: dict) -> float:
    derived = manifest.get("derived_data") or {}
    value = derived.get("depth_png_meters_per_unit", DEFAULT_PNG_METERS)
    value = float(value)
    if value <= 0:
        raise DatasetError("depth_png_meters_per_unit must be positive")
    return value


def read_depth_meters(path: Path, png_meters: float) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".png":
        image = read_png(path)
        if image.ndim != 2 or image.dtype != np.uint16:
            raise DatasetError(f"Depth PNG must be single-channel uint16: {path}")
        depth = image.astype(np.float64) * png_meters
    elif suffix == ".exr":
        depth = _read_exr_depth(path).astype(np.float64)
    else:
        raise DatasetError(f"Unsupported depth file: {path}")
    invalid = ~np.isfinite(depth) | (depth <= 0.0) | (depth >= DEPTH_FAR_M)
    depth = depth.copy()
    depth[invalid] = 0.0
    return depth


def read_mask(path: Path) -> np.ndarray:
    image = read_png(path)
    if image.ndim == 2:
        foreground = image > 0
    else:
        alpha = image[:, :, -1] if image.shape[2] == 4 else image.max(axis=2)
        foreground = alpha > 0
    return np.where(foreground, np.uint8(255), np.uint8(0))


def check_dataset(root: Path, frame_start: int = 0, frame_end: int | None = None, stride: int = 1) -> dict:
    """Return a report. Raise DatasetError when the selected frames are incomplete."""
    root = Path(root)
    problems: list[str] = []
    manifest = None
    rows = None
    try:
        manifest = read_manifest(root)
    except DatasetError as exc:
        problems.append(str(exc))
    try:
        rows = read_pose_labels(root)
    except DatasetError as exc:
        problems.append(str(exc))
    if problems:
        raise DatasetError("\n".join(problems))

    indices = selected_indices(rows, frame_start, frame_end, stride)
    by_index = {row["frame_index"]: row for row in rows}
    missing_rgb, missing_depth, missing_mask = [], [], []
    for index in indices:
        row = by_index[index]
        if not rgb_path(root, index).is_file():
            missing_rgb.append(index)
        if first_existing(depth_candidates(root, index, row)) is None:
            missing_depth.append(index)
        if first_existing(mask_candidates(root, index, row)) is None:
            missing_mask.append(index)
    report = {
        "dataset_root": str(root),
        "frame_count": len(indices),
        "frame_start": indices[0],
        "frame_end": indices[-1],
        "missing_rgb": missing_rgb,
        "missing_depth": missing_depth,
        "missing_mask": missing_mask,
        "resolution_px": (manifest.get("camera") or {}).get("resolution_px"),
    }
    gaps = []
    for name, values in (("rgb", missing_rgb), ("depth", missing_depth), ("mask", missing_mask)):
        if values:
            preview = ", ".join(str(index) for index in values[:12])
            suffix = "" if len(values) <= 12 else f" ... ({len(values)} frames)"
            gaps.append(f"missing {name}: {preview}{suffix}")
    if gaps:
        raise DatasetError("\n".join(gaps))
    return report


def maximum_depth_m(root: Path, indices: list[int], rows: list[dict], png_meters: float) -> float:
    by_index = {row["frame_index"]: row for row in rows}
    maximum = 0.0
    for index in indices:
        path = first_existing(depth_candidates(root, index, by_index[index]))
        if path is None:
            raise DatasetError(f"Missing depth for frame {index}")
        depth = read_depth_meters(path, png_meters)
        if np.any(depth > 0):
            maximum = max(maximum, float(depth.max()))
    if maximum <= 0:
        raise DatasetError("Selected frames have no positive depth")
    return maximum


def resolve_meters_per_unit(config: dict, max_depth_m: float) -> float:
    requested = config.get("meters_per_unit")
    if requested is not None:
        value = float(requested)
        if value <= 0:
            raise DatasetError("meters_per_unit must be positive")
        return value
    target = float(config.get("target_max_depth_units", 3.0))
    if target <= 0:
        raise DatasetError("target_max_depth_units must be positive")
    return max_depth_m / target


def tracker_zfar(config: dict, max_depth_m: float, meters_per_unit: float) -> float:
    scaled_max = float(max_depth_m) / float(meters_per_unit)
    margin = float(config.get("zfar_margin_units", 1.0))
    if margin < 0:
        raise DatasetError("zfar_margin_units must be nonnegative")
    return scaled_max + margin


def pack_video(dataset_root: Path, video_dir: Path, indices: list[int], rows: list[dict], meters_per_unit: float, manifest: dict) -> dict:
    dataset_root = Path(dataset_root)
    video_dir = Path(video_dir)
    if video_dir.exists():
        shutil.rmtree(video_dir)
    for name in ("rgb", "depth", "masks"):
        (video_dir / name).mkdir(parents=True)

    intrinsics = np.asarray(manifest["camera"]["K"], dtype=np.float64)
    np.savetxt(video_dir / "cam_K.txt", intrinsics, fmt="%.10f")
    png_meters = png_depth_meters(manifest)
    by_index = {row["frame_index"]: row for row in rows}
    kept_rows = []
    for index in indices:
        row = by_index[index]
        stem = f"{index:06d}"
        shutil.copy2(rgb_path(dataset_root, index), video_dir / "rgb" / f"{stem}.png")
        depth_path = first_existing(depth_candidates(dataset_root, index, row))
        mask_path = first_existing(mask_candidates(dataset_root, index, row))
        depth_m = read_depth_meters(depth_path, png_meters)
        tracker_mm = np.zeros(depth_m.shape, dtype=np.uint16)
        valid = depth_m > 0
        scaled = np.rint(depth_m[valid] / meters_per_unit * 1000.0)
        if np.any(scaled > np.iinfo(np.uint16).max):
            raise DatasetError(
                f"Frame {index} depth exceeds uint16 millimeters after scaling by meters_per_unit={meters_per_unit}"
            )
        tracker_mm[valid] = scaled.astype(np.uint16)
        write_png(video_dir / "depth" / f"{stem}.png", tracker_mm)
        write_png(video_dir / "masks" / f"{stem}.png", read_mask(mask_path))
        kept = {
            "frame_index": index,
            "id": stem,
            "target_to_camera_opencv": pose_matrix(row).tolist(),
        }
        kept_rows.append(kept)

    scale_record = {
        "meters_per_unit": meters_per_unit,
        "depth_encoding": "uint16 millimeters in tracker units; BundleSDF divides by 1000",
        "metric_from_tracker": "multiply translations by meters_per_unit",
        "frames": kept_rows,
    }
    (video_dir / "scale.json").write_text(json.dumps(scale_record, indent=2) + "\n", encoding="utf-8")
    return scale_record


def prepare_video(config: dict, dataset_root: Path | None = None, video_dir: Path | None = None) -> dict:
    root = Path(dataset_root or config["dataset_root"])
    report = check_dataset(root, int(config.get("frame_start", 0)), config.get("frame_end"), int(config.get("stride", 1)))
    manifest = read_manifest(root)
    rows = read_pose_labels(root)
    indices = selected_indices(rows, int(config.get("frame_start", 0)), config.get("frame_end"), int(config.get("stride", 1)))
    max_depth = maximum_depth_m(root, indices, rows, png_depth_meters(manifest))
    meters_per_unit = resolve_meters_per_unit(config, max_depth)
    destination = Path(video_dir) if video_dir is not None else Path(config["output_dir"]) / "video"
    record = pack_video(root, destination, indices, rows, meters_per_unit, manifest)
    record["max_depth_m"] = max_depth
    record["zfar_tracker_units"] = tracker_zfar(config, max_depth, meters_per_unit)
    record["frame_count"] = report["frame_count"]
    record["video_dir"] = str(destination)
    return record


def _read_exr_depth(path: Path) -> np.ndarray:
    try:
        import Imath
        import OpenEXR
    except ImportError as exc:
        raise DatasetError(
            "Reading OpenEXR depth requires the OpenEXR Python package. "
            "depth_png_5mm can be used instead."
        ) from exc
    exr = OpenEXR.InputFile(str(path))
    header = exr.header()
    window = header["dataWindow"]
    width = window.max.x - window.min.x + 1
    height = window.max.y - window.min.y + 1
    channels = header["channels"]
    name = "Depth.V" if "Depth.V" in channels else next(iter(channels))
    raw = exr.channel(name, Imath.PixelType(Imath.PixelType.FLOAT))
    exr.close()
    return np.frombuffer(raw, dtype=np.float32).reshape(height, width).copy()
