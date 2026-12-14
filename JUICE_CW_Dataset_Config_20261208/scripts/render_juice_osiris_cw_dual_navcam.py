"""Render left/right JUICE NAVCAM-1 and NAVCAM-2 views of the CW approach."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector


ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_BLEND = ROOT / "renders" / "juice_osiris_cw_observer_external_v4" / "external_scene" / "juice_osiris_cw_real_approach.blend"
TRAJECTORY = ROOT / "data" / "juice_osiris_cw_smooth_spiral_v2" / "trajectory.csv"
OUTPUT = ROOT / "renders" / "juice_osiris_cw_observer_external_v4" / "left_navcam"
FFMPEG = Path(r"C:\Users\lenovo\Miniconda3\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe")

NAVCAM2_POSITION = Vector((1.106, -0.563, 3.364))
NAVCAM2_TK_ANGLES_DEG = (-0.00137778, 0.1680612, -0.4697202)  # SPICE axes (3, 2, 1)
OPTICAL_CENTER_OFFSET = Vector((0.0, 0.0, 0.157000303))
FPS = 25
PANEL_SIZE = 720
TARGET_DRIFT_ACCEL_M_S2 = 1.0e-7
TARGET_SPIN_RATE_DEG_S = 0.01


def cli_args():
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--trajectory", type=Path, default=TRAJECTORY)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--render-video", action="store_true")
    parser.add_argument("--mild-dynamics", action="store_true")
    parser.add_argument("--navcam1-only", action="store_true")
    parser.add_argument("--ffmpeg", help="FFmpeg executable for the optional dual NAVCAM output")
    return vars(parser.parse_args(args))


def read_rows(path=TRAJECTORY):
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if len(rows) < 2 or any(a["time_s"] >= b["time_s"] for a, b in zip(rows, rows[1:])):
        raise ValueError("The trajectory requires at least two samples in increasing time order")
    return rows


def target_offset_and_rotation(time_s: float, mild_dynamics: bool):
    if not mild_dynamics:
        return Vector((0.0, 0.0, 0.0)), Quaternion((1.0, 0.0, 0.0, 0.0))
    drift_y = 0.5 * TARGET_DRIFT_ACCEL_M_S2 * time_s * time_s
    spin_angle = math.radians(TARGET_SPIN_RATE_DEG_S * time_s)
    return Vector((0.0, drift_y, 0.0)), Quaternion((0.0, 0.0, 1.0), spin_angle)


def actual_range(row, mild_dynamics: bool):
    offset, _ = target_offset_and_rotation(row["time_s"], mild_dynamics)
    dx = row["x_radial_m"] - offset.x
    dy = row["y_along_track_m"] - offset.y
    dz = row["z_orbit_normal_m"] - offset.z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def set_ffmpeg(scene):
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"


def make_navcam2(scene, navcam1_mount, navcam1_camera, navcam1_housing):
    observer = bpy.data.objects["JUICE_Observer_Frame"]
    mount2 = bpy.data.objects.get("JUICE_NAVCAM2_Mount")
    camera2 = bpy.data.objects.get("JUICE_NAVCAM2_Camera")
    if mount2 is None:
        mount2 = bpy.data.objects.new("JUICE_NAVCAM2_Mount", None)
        scene.collection.objects.link(mount2)
        mount2.parent = observer
        mount2.matrix_parent_inverse = Matrix.Identity(4)
        mount2.location = NAVCAM2_POSITION
        a3, a2, a1 = (math.radians(value) for value in NAVCAM2_TK_ANGLES_DEG)
        mount2.rotation_mode = "QUATERNION"
        mount2.rotation_quaternion = Euler((a1, a2, a3), "XYZ").to_quaternion()

        housing2 = navcam1_housing.copy()
        housing2.data = navcam1_housing.data
        housing2.name = "juice_sc_navcam2_v01"
        scene.collection.objects.link(housing2)
        housing2.parent = mount2
        housing2.matrix_parent_inverse = Matrix.Identity(4)
        housing2.location = navcam1_housing.location.copy()
        housing2.rotation_mode = navcam1_housing.rotation_mode
        housing2.rotation_quaternion = navcam1_housing.rotation_quaternion.copy()
        housing2.scale = navcam1_housing.scale.copy()

    if camera2 is None:
        data2 = bpy.data.cameras.new("JUICE_NAVCAM2_4deg")
        data2.type = "PERSP"
        data2.lens = navcam1_camera.data.lens
        data2.sensor_width = 36.0
        data2.sensor_height = 36.0
        data2.sensor_fit = "HORIZONTAL"
        data2.clip_start = 0.01
        data2.clip_end = 5000.0
        camera2 = bpy.data.objects.new("JUICE_NAVCAM2_Camera", data2)
        scene.collection.objects.link(camera2)
        camera2.parent = mount2
        camera2.matrix_parent_inverse = Matrix.Identity(4)
        camera2.location = OPTICAL_CENTER_OFFSET
        camera2.rotation_mode = "QUATERNION"
        camera2.rotation_quaternion = Quaternion((0.0, 1.0, 0.0, 0.0))

    navcam1_camera.data.clip_start = 0.01
    navcam1_camera.data.clip_end = 5000.0
    return mount2, camera2


def add_camera_label(scene, camera, name, text):
    label = bpy.data.objects.get(name)
    if label is not None:
        return label
    font = bpy.data.curves.new(name + "_Font", type="FONT")
    font.body = text
    font.size = 0.014
    font.extrude = 0.0
    font.bevel_depth = 0.0
    label = bpy.data.objects.new(name, font)
    scene.collection.objects.link(label)
    label.parent = camera
    label.matrix_parent_inverse = Matrix.Identity(4)
    label.location = (-0.165, 0.137, -5.0)
    label.rotation_euler = (0.0, 0.0, 0.0)
    material = bpy.data.materials.new(name + "_Emission")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (0.92, 0.96, 1.0, 1.0)
    emission.inputs["Strength"].default_value = 1.25
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(emission.outputs[0], output.inputs["Surface"])
    label.data.materials.append(material)
    return label


def aim_both_cameras(observer, mount1, camera1, mount2, camera2, rows, mild_dynamics: bool):
    if observer.animation_data:
        observer.animation_data_clear()
    target = bpy.data.objects["Osiris_Target_Frame"]
    if target.animation_data:
        target.animation_data_clear()
    target.location = (0.0, 0.0, 0.0)
    target.rotation_mode = "QUATERNION"
    target.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))

    q1 = mount1.rotation_quaternion.copy()
    q2 = mount2.rotation_quaternion.copy()
    q_avg = q1.slerp(q2, 0.5)
    optical_point = (
        mount1.location + q1 @ camera1.location + mount2.location + q2 @ camera2.location
    ) * 0.5
    prior = None
    for index, row in enumerate(rows):
        position = Vector((row["x_radial_m"], row["y_along_track_m"], row["z_orbit_normal_m"]))
        target_position, target_rotation = target_offset_and_rotation(row["time_s"], mild_dynamics)
        desired_q = Quaternion((1.0, 0.0, 0.0, 0.0))
        for _ in range(6):
            body_q = desired_q @ q_avg.inverted()
            camera_midpoint = position + body_q @ optical_point
            desired_q = (target_position - camera_midpoint).normalized().to_track_quat("Z", "Y")
        body_q = desired_q @ q_avg.inverted()
        if prior is not None and prior.dot(body_q) < 0.0:
            body_q = Quaternion((-body_q.w, -body_q.x, -body_q.y, -body_q.z))
        observer.location = position
        observer.rotation_mode = "QUATERNION"
        observer.rotation_quaternion = body_q
        target.location = target_position
        target.rotation_quaternion = target_rotation
        frame = index + 1
        observer.keyframe_insert(data_path="location", frame=frame, group="C-W Relative Position")
        observer.keyframe_insert(data_path="rotation_quaternion", frame=frame, group="Dual NAVCAM Target Pointing")
        target.keyframe_insert(data_path="location", frame=frame, group="Mild LVLH Target Drift")
        target.keyframe_insert(data_path="rotation_quaternion", frame=frame, group="Mild Target Spin")
        prior = body_q.copy()
    for obj in (observer, target):
        if obj.animation_data and obj.animation_data.action:
            for curve in obj.animation_data.action.fcurves:
                for key in curve.keyframe_points:
                    key.interpolation = "LINEAR"


def setup_scene(scene, rows, output, mild_dynamics: bool):
    observer = bpy.data.objects["JUICE_Observer_Frame"]
    target = bpy.data.objects["Osiris_Target_Frame"]
    mount1 = bpy.data.objects["JUICE_NAVCAM1_Mount"]
    camera1 = bpy.data.objects["JUICE_NAVCAM1_Camera"]
    housing1 = bpy.data.objects["juice_sc_navcam1_v01"]
    # The exterior overview enlarges both spacecraft for readability. Restore
    # physical scale for the onboard camera view and sensor-to-model geometry.
    observer.scale = (1.0, 1.0, 1.0)
    target.scale = (1.0, 1.0, 1.0)
    mount2, camera2 = make_navcam2(scene, mount1, camera1, housing1)
    aim_both_cameras(observer, mount1, camera1, mount2, camera2, rows, mild_dynamics)

    for obj in list(scene.objects):
        if obj.type == "CAMERA" and obj not in (camera1, camera2):
            bpy.data.objects.remove(obj, do_unlink=True)
            continue
        if obj.name.startswith("C_W_Approach_") or obj.name in ("JUICE_Tracker_Label", "OSIRIS_Target_Label"):
            # These are overview-only path graphics; keep the sensor footage
            # free of synthetic HUD geometry and inspection labels.
            obj.hide_render = True
        if obj.type == "MESH" and obj.parent in (observer, target):
            obj.hide_render = False
            obj.hide_viewport = False
            obj.hide_set(False)

    label1 = add_camera_label(scene, camera1, "NAVCAM1_View_Label", "NAVCAM-1  |  4 deg FOV")
    label2 = add_camera_label(scene, camera2, "NAVCAM2_View_Label", "NAVCAM-2  |  4 deg FOV")
    scene.camera = camera1
    scene.frame_start = 1
    scene.frame_end = len(rows)
    scene.render.fps = FPS
    scene.render.fps_base = 1.0
    scene.render.resolution_x = PANEL_SIZE
    scene.render.resolution_y = PANEL_SIZE
    scene.render.resolution_percentage = 100
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 48
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 2.6
    fill = bpy.data.objects.get("Earthshine_Fill_Assumption")
    if fill is not None and fill.type == "LIGHT":
        fill.data.energy = 1.25
    scene.render.use_motion_blur = False
    set_ffmpeg(scene)
    scene.render.filepath = str(output / "juice_osiris_cw_dual_navcam.mp4")
    scene.frame_set(1)
    label1.hide_render = False
    label2.hide_render = True
    return observer, target, mount1, camera1, mount2, camera2, label1, label2


def render_preview(scene, cameras, labels, rows, output):
    preview = output / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    scene.render.image_settings.file_format = "PNG"
    for cam, label, other_label, prefix in (
        (cameras[0], labels[0], labels[1], "left_navcam1"),
        (cameras[1], labels[1], labels[0], "right_navcam2"),
    ):
        scene.camera = cam
        label.hide_render = False
        other_label.hide_render = True
        for frame in sorted(set((1, (len(rows) + 1) // 2, len(rows)))):
            scene.frame_set(frame)
            scene.render.filepath = str(preview / f"{prefix}_{frame:04d}.png")
            bpy.ops.render.render(write_still=True)
    set_ffmpeg(scene)
    scene.camera = cameras[0]
    scene.frame_set(1)
    scene.render.filepath = str(output / "juice_osiris_cw_dual_navcam.mp4")


def render_camera_video(scene, camera, label, other_label, prefix, temp_dir):
    scene.camera = camera
    label.hide_render = False
    other_label.hide_render = True
    set_ffmpeg(scene)
    base = temp_dir / prefix
    scene.render.filepath = str(base)
    scene.frame_set(1)
    bpy.ops.render.render(animation=True)
    candidates = sorted(temp_dir.glob(prefix + "*.mp4"))
    if not candidates:
        raise RuntimeError(f"Blender did not produce an MP4 for {prefix}: {list(temp_dir.iterdir())}")
    return candidates[-1]


def compose_video(left, right, output, ffmpeg):
    executable = ffmpeg or shutil.which("ffmpeg") or (str(FFMPEG) if FFMPEG.is_file() else None)
    if not executable:
        raise FileNotFoundError("Use --ffmpeg or add FFmpeg to PATH for dual NAVCAM composition")
    command = [
        str(executable), "-hide_banner", "-y", "-i", str(left), "-i", str(right),
        "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]", "-map", "[v]",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ]
    subprocess.run(command, check=True)


def write_manifest(rows, output, blend, trajectory, mild_dynamics: bool, navcam1_only: bool):
    manifest = {
        "scenario_status": "Hypothetical rendering scenario; not a flown JUICE or OSIRIS-REx rendezvous",
        "target_model": "Local OSIRIS PBR spacecraft model, with optional mild LVLH drift and slow spin",
        "observer_model": "ESA/SOC simplified JUICE CAD with 04 deep-oxidized-service baked materials",
        "trajectory_model": "Relative-motion trajectory sampled from the selected C-W case",
        "trajectory_csv": str(trajectory),
        "range_start_m": actual_range(rows[0], mild_dynamics),
        "range_end_m": actual_range(rows[-1], mild_dynamics),
        "physical_duration_s": rows[-1]["time_s"] - rows[0]["time_s"],
        "sample_interval_s": rows[1]["time_s"] - rows[0]["time_s"],
        "frame_count": len(rows),
        "playback_fps": FPS,
        "video_duration_s": len(rows) / FPS,
        "video_resolution_px": [PANEL_SIZE if navcam1_only else PANEL_SIZE * 2, PANEL_SIZE],
        "left_view": {
            "camera": "JUICE_NAVCAM1_Camera",
            "instrument_frame": "JUICE_NAVCAM-1",
            "mount_position_in_spacecraft_m": [0.902, -0.424, 3.364],
            "fov_deg": [4.0, 4.0],
            "render_resolution_px": [PANEL_SIZE, PANEL_SIZE],
        },
        "right_view": {
            "camera": "JUICE_NAVCAM2_Camera",
            "instrument_frame": "JUICE_NAVCAM-2",
            "mount_position_in_spacecraft_m": list(NAVCAM2_POSITION),
            "frame_kernel_euler_xyz_deg": [NAVCAM2_TK_ANGLES_DEG[2], NAVCAM2_TK_ANGLES_DEG[1], NAVCAM2_TK_ANGLES_DEG[0]],
            "fov_deg": [4.0, 4.0],
            "render_resolution_px": [PANEL_SIZE, PANEL_SIZE],
        },
        "attitude_policy": "Observer body tracks the perturbed target along the bisector of the NAVCAM-1 and NAVCAM-2 boresights so both onboard views retain it",
        "mild_target_dynamics": {
            "enabled": mild_dynamics,
            "along_track_acceleration_m_s2": TARGET_DRIFT_ACCEL_M_S2 if mild_dynamics else 0.0,
            "along_track_offset_end_m": 0.5 * TARGET_DRIFT_ACCEL_M_S2 * rows[-1]["time_s"] ** 2 if mild_dynamics else 0.0,
            "spin_axis": "LVLH orbit normal (+Z)",
            "spin_rate_deg_s": TARGET_SPIN_RATE_DEG_S if mild_dynamics else 0.0,
            "spin_angle_end_deg": TARGET_SPIN_RATE_DEG_S * rows[-1]["time_s"] if mild_dynamics else 0.0,
            "interpretation": "Illustrative sensitivity case; perturbation values are assumptions, not measured spacecraft telemetry",
        },
        "blend": str(blend),
        "video": str(output / ("juice_osiris_cw_navcam1.mp4" if navcam1_only else "juice_osiris_cw_dual_navcam.mp4")),
        "calibration_sources": [
            "https://juicesoc.esac.esa.int/help/82_spacecraft_model.html",
            "Local ESA JUICE frame kernel juice_v46.tf and NAVCAM instrument kernel juice_navcam_v02.ti",
        ],
    }
    (output / "render_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    args = cli_args()
    output = args["output"].resolve()
    output.mkdir(parents=True, exist_ok=True)
    temp_dir = output / "_camera_streams"
    temp_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    trajectory = args["trajectory"].resolve()
    rows = read_rows(trajectory)
    state = setup_scene(scene, rows, output, args["mild_dynamics"])
    observer, target, mount1, camera1, mount2, camera2, label1, label2 = state
    blend_path = output / "juice_osiris_cw_dual_navcam.blend"
    scene.camera = camera1
    set_ffmpeg(scene)
    scene.render.filepath = str(output / "juice_osiris_cw_dual_navcam.mp4")
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    write_manifest(rows, output, blend_path, trajectory, args["mild_dynamics"], args["navcam1_only"])

    if args["preview"]:
        render_preview(scene, (camera1, camera2), (label1, label2), rows, output)
        scene.camera = camera1
        scene.frame_set(1)
        set_ffmpeg(scene)
        scene.render.filepath = str(output / "juice_osiris_cw_dual_navcam.mp4")
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    if args["render_video"]:
        left = render_camera_video(scene, camera1, label1, label2, "left_navcam1_", temp_dir)
        if args["navcam1_only"]:
            destination = output / "juice_osiris_cw_navcam1.mp4"
            destination.unlink(missing_ok=True)
            left.replace(destination)
        else:
            right = render_camera_video(scene, camera2, label2, label1, "right_navcam2_", temp_dir)
            compose_video(left, right, output / "juice_osiris_cw_dual_navcam.mp4", args["ffmpeg"])
        scene.camera = camera1
        label1.hide_render = False
        label2.hide_render = True
        scene.frame_set(1)
        set_ffmpeg(scene)
        name = "juice_osiris_cw_navcam1.mp4" if args["navcam1_only"] else "juice_osiris_cw_dual_navcam.mp4"
        scene.render.filepath = str(output / name)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        if not args["navcam1_only"]:
            right.unlink(missing_ok=True)
        left.unlink(missing_ok=True)
        try:
            temp_dir.rmdir()
        except OSError:
            pass
        print(f"Rendered video: {output / name}", flush=True)


if __name__ == "__main__":
    main()
