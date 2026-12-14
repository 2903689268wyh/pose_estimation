"""Render clean JUICE NAVCAM-1 PNGs and aligned target poses with Blender 4.0."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector


sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_juice_osiris_cw_dual_navcam import (
    NAVCAM2_POSITION,
    NAVCAM2_TK_ANGLES_DEG,
    OPTICAL_CENTER_OFFSET,
)
from render_juice_osiris_cw_real_approach import configure_lighting


AXES = ("x_radial_m", "y_along_track_m", "z_orbit_normal_m")
BLENDER_TO_OPENCV = Matrix.Diagonal(Vector((1.0, -1.0, -1.0, 1.0)))


def arguments():
    raw_args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--frame-start", type=int, default=0, help="First CSV sample, zero-based and inclusive")
    parser.add_argument("--frame-end", type=int, help="Last CSV sample, zero-based and inclusive")
    parser.add_argument("--engine", choices=("cycles", "eevee"), type=str.lower, default="cycles")
    parser.add_argument("--device", choices=("cpu", "cuda", "optix", "hip", "oneapi", "metal"),
                        type=str.lower, default="cpu", help="Cycles render device")
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args(raw_args)
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.engine == "eevee" and args.device != "cpu":
        parser.error("Eevee selects its own OpenGL device; omit --device when using Eevee")
    return args


def read_trajectory(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [(float(row["time_s"]), tuple(float(row[key]) for key in AXES)) for row in csv.DictReader(stream)]
    if not rows or any(not math.isfinite(value) for time_s, xyz in rows for value in (time_s, *xyz)):
        raise ValueError(f"Invalid or empty trajectory: {path}")
    if rows[0][0] < 0 or any(a[0] >= b[0] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"Trajectory times must be nonnegative and strictly increasing: {path}")
    return rows


def configure_render(scene, camera, resolution, fov, args):
    if resolution < 1 or not 0.0 < fov < 180.0:
        raise ValueError("Invalid camera resolution or full field of view")
    data = camera.data
    data.type = "PERSP"
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = data.sensor_height = 36.0
    data.lens = data.sensor_width / (2.0 * math.tan(math.radians(fov) / 2.0))
    data.shift_x = data.shift_y = 0.0
    data.clip_start, data.clip_end = 0.01, 5000.0
    data.dof.use_dof = False
    scene.camera = camera
    render = scene.render
    render.resolution_x = render.resolution_y = resolution
    render.pixel_aspect_x = render.pixel_aspect_y = 1.0
    render.resolution_percentage = 100
    render.use_border = False
    render.use_motion_blur = False
    render.film_transparent = False
    render.use_sequencer = False
    render.use_compositing = False
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    render.image_settings.color_depth = "8"
    render.image_settings.compression = 15
    render.fps, render.fps_base = 25, 1.0
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 2.6

    if args.engine == "eevee":
        render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = args.samples
        device = "OpenGL"
    else:
        render.engine = "CYCLES"
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = True
        if args.device == "cpu":
            scene.cycles.device = "CPU"
        else:
            preferences = bpy.context.preferences.addons["cycles"].preferences
            preferences.compute_device_type = args.device.upper()
            preferences.refresh_devices()
            devices = [gpu for gpu in preferences.devices if gpu.type == args.device.upper()]
            if not devices:
                raise RuntimeError(f"No {args.device.upper()} device detected by Cycles")
            for gpu in preferences.devices:
                gpu.use = gpu in devices
            scene.cycles.device = "GPU"
        device = args.device.upper()

    focal = data.lens / data.sensor_width * resolution
    center = (resolution - 1) / 2.0
    return device, [[focal, 0.0, center], [0.0, focal, center], [0.0, 0.0, 1.0]]


def prepare_models(scene):
    observer = scene.objects["JUICE_Observer_Frame"]
    target = scene.objects["Osiris_Target_Frame"]
    mount = scene.objects["JUICE_NAVCAM1_Mount"]
    camera = scene.objects["JUICE_NAVCAM1_Camera"]
    descendants = set(observer.children_recursive) | set(target.children_recursive)
    for obj in scene.objects:
        if obj.type == "MESH" and obj in descendants:
            obj.hide_viewport = obj.hide_render = False
            obj.hide_set(False)
        elif obj.type in {"FONT", "CURVE", "MESH"}:
            obj.hide_render = True
    for root in (observer, target):
        root.animation_data_clear()
        root.scale = (1.0, 1.0, 1.0)
        root.rotation_mode = "QUATERNION"
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    configure_lighting(scene)

    # v7's observer body points the average NAVCAM boresight at the target.
    # NAVCAM-2 is needed for pointing geometry only and need not be rendered.
    q1 = mount.rotation_quaternion.copy()
    q2 = Euler(tuple(math.radians(angle) for angle in reversed(NAVCAM2_TK_ANGLES_DEG)), "XYZ").to_quaternion()
    inverse_bisector = q1.slerp(q2, 0.5).inverted()
    midpoint = (mount.location + q1 @ camera.location + NAVCAM2_POSITION + q2 @ OPTICAL_CENTER_OFFSET) * 0.5
    return observer, target, camera, inverse_bisector, midpoint


def position_models(observer, target, observer_xyz, time_s, acceleration, spin_rate, inverse_bisector, midpoint):
    observer.location = observer_xyz
    target.location = (0.0, 0.5 * acceleration * time_s**2, 0.0)
    target.rotation_quaternion = Quaternion((0.0, 0.0, 1.0), math.radians(spin_rate * time_s))
    pointing = Quaternion()
    for _ in range(6):
        body = pointing @ inverse_bisector
        direction = target.location - (observer.location + body @ midpoint)
        if direction.length < 1e-6:
            raise ValueError("Target and NAVCAM optical midpoint coincide")
        pointing = direction.normalized().to_track_quat("Z", "Y")
    observer.rotation_quaternion = pointing @ inverse_bisector


def as_list(matrix):
    return [list(row) for row in matrix]


def capture_pose(observer, target, camera, index, time_s, image_path):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    camera_world = camera.evaluated_get(depsgraph).matrix_world.copy()
    target_world = target.evaluated_get(depsgraph).matrix_world.copy()
    observer_world = observer.evaluated_get(depsgraph).matrix_world.copy()
    return {
        "frame_index": index,
        "blender_frame": index + 1,
        "time_s": time_s,
        "image": image_path.as_posix(),
        "range_m": (observer_world.translation - target_world.translation).length,
        "camera_range_m": (camera_world.translation - target_world.translation).length,
        "target_to_camera_opencv": as_list(BLENDER_TO_OPENCV @ camera_world.inverted() @ target_world),
        "world_from_camera_blender": as_list(camera_world),
        "world_from_target": as_list(target_world),
        "world_from_observer": as_list(observer_world),
    }


def main():
    args = arguments()
    if not bpy.data.filepath:
        raise RuntimeError("Open the packed JUICE source Blend before running this script")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    trajectory = (args.config.resolve().parent / config["cases"][args.case]["trajectory_csv"]).resolve()
    rows = read_trajectory(trajectory)
    start = args.frame_start
    end = args.frame_end if args.frame_end is not None else len(rows) - 1
    if not 0 <= start <= end < len(rows):
        raise ValueError(f"Invalid inclusive frame interval {start}..{end} for {len(rows)} trajectory samples")
    settings = config["camera"]
    resolution, fov = int(settings["resolution_px"]), float(settings["full_fov_deg"])
    motion = config["target_motion"]
    acceleration = float(motion["along_track_acceleration_m_s2"])
    spin_rate = float(motion["spin_rate_deg_s"])
    if not all(math.isfinite(value) for value in (acceleration, spin_rate)):
        raise ValueError("Target motion parameters must be finite")

    scene = bpy.context.scene
    observer, target, camera, inverse_bisector, midpoint = prepare_models(scene)
    device, intrinsics = configure_render(scene, camera, resolution, fov, args)
    scene.frame_start, scene.frame_end = 1, len(rows)
    output = args.output_dir.resolve()
    (output / "frames").mkdir(parents=True, exist_ok=True)
    labels = output / "pose_labels.jsonl"
    temporary_labels = output / "pose_labels.jsonl.tmp"

    with temporary_labels.open("w", encoding="utf-8") as stream:
        for index in range(start, end + 1):
            time_s, observer_xyz = rows[index]
            scene.frame_set(index + 1)
            position_models(observer, target, observer_xyz, time_s, acceleration, spin_rate, inverse_bisector, midpoint)
            image_path = Path("frames") / f"frame_{index:06d}.png"
            label = capture_pose(observer, target, camera, index, time_s, image_path)
            scene.render.filepath = str(output / image_path)
            bpy.ops.render.render(write_still=True)
            stream.write(json.dumps(label, separators=(",", ":"), allow_nan=False) + "\n")
            print(f"{args.case}: rendered sample {index} of {end} at t={time_s:.3f} s", flush=True)
    temporary_labels.replace(labels)

    manifest = {
        "case": args.case,
        "source_blend": bpy.data.filepath,
        "trajectory_csv": str(trajectory),
        "frame_start": start,
        "frame_end": end,
        "frame_count": end - start + 1,
        "frame_ids": "Zero-based trajectory sample indices. Blender frames use frame_index + 1.",
        "pose_labels": labels.name,
        "camera": {
            "object": camera.name,
            "resolution_px": [resolution, resolution],
            "full_fov_deg": fov,
            "K": intrinsics,
            "pixel_convention": "Integer pixel centers, zero-indexed",
            "distortion": "None, ideal Blender pinhole",
        },
        "matrix_convention": "Row-major homogeneous matrices applied to column vectors. World is nominal LVLH in meters. OpenCV camera axes are +X right, +Y down, +Z forward.",
        "target_frame": "Osiris_Target_Frame (the packed model's AABB-centered body frame)",
        "target_motion": {"along_track_acceleration_m_s2": acceleration, "spin_rate_deg_s": spin_rate},
        "renderer": {"blender_version": bpy.app.version_string, "engine": scene.render.engine, "device": device, "samples": args.samples},
    }
    manifest_path = output / "render_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
