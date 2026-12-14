"""Create an exterior, photorealistic two-spacecraft CW approach animation.

Run with Blender 4.0 after pointing it at the baked JUICE/Osiris scene:
  blender --background JUICE_04_oxidized_service.blend --python \
    scripts/render_juice_osiris_cw_real_approach.py -- --preview
  blender --background JUICE_04_oxidized_service.blend --python \
    scripts/render_juice_osiris_cw_real_approach.py -- --render-video
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector


ROOT = Path(__file__).resolve().parents[1]
SOURCE_BLEND = ROOT / "renders" / "juice_osiris_cw_detailed_v3" / "04_oxidized_service" / "JUICE_04_oxidized_service.blend"
TRAJECTORY = ROOT / "data" / "juice_osiris_cw_smooth_spiral_v2" / "trajectory.csv"
OUTPUT = ROOT / "renders" / "juice_osiris_cw_observer_external_v4" / "external_scene"
TARGET_DRIFT_ACCEL_M_S2 = 1.0e-7
TARGET_SPIN_RATE_DEG_S = 0.01


def arguments() -> argparse.Namespace:
    raw = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--trajectory", type=Path, default=TRAJECTORY)
    parser.add_argument("--preview", action="store_true", help="Render start, middle, and end frames")
    parser.add_argument("--render-video", action="store_true", help="Render the complete MP4")
    parser.add_argument("--mild-dynamics", action="store_true", help="Add a mild target drift and slow spin test case")
    parser.add_argument("--resolution-x", type=int, default=1280)
    parser.add_argument("--resolution-y", type=int, default=720)
    return parser.parse_args(raw)


def read_trajectory(path: Path) -> list[dict[str, float]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if len(rows) < 2:
        raise ValueError("The CW trajectory must contain at least two samples")
    if any(rows[i]["time_s"] >= rows[i + 1]["time_s"] for i in range(len(rows) - 1)):
        raise ValueError("Trajectory timestamps must increase strictly")
    return rows


def target_offset_and_rotation(time_s: float, mild_dynamics: bool):
    if not mild_dynamics:
        return Vector((0.0, 0.0, 0.0)), Quaternion((1.0, 0.0, 0.0, 0.0))
    # Illustrative LVLH perturbation: constant acceleration along track and a
    # slow single-axis rotation about the orbit normal.
    drift_y = 0.5 * TARGET_DRIFT_ACCEL_M_S2 * time_s * time_s
    spin_angle = math.radians(TARGET_SPIN_RATE_DEG_S * time_s)
    return Vector((0.0, drift_y, 0.0)), Quaternion((0.0, 0.0, 1.0), spin_angle)


def perturbed_range(row: dict[str, float], mild_dynamics: bool) -> float:
    offset, _ = target_offset_and_rotation(row["time_s"], mild_dynamics)
    dx = row["x_radial_m"] - offset.x
    dy = row["y_along_track_m"] - offset.y
    dz = row["z_orbit_normal_m"] - offset.z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def top_level_root(obj):
    current = obj
    while current.parent is not None:
        current = current.parent
    return current


def emission_material(name: str, color: tuple[float, float, float], strength: float):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1.0)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (*color, 1.0)
    emission.inputs["Strength"].default_value = strength
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(emission.outputs[0], output.inputs["Surface"])
    return material


def add_distant_stars(scene, seed: int = 61, count: int = 1700):
    """Add subpixel emissive stars on a distant shell for a quiet space backdrop."""
    rng = random.Random(seed)
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    material_ids: list[int] = []
    shell_radius = 16000.0
    mats = [
        emission_material("Star_White", (0.66, 0.77, 1.0), 1.2),
        emission_material("Star_Warm", (1.0, 0.78, 0.56), 0.85),
        emission_material("Star_Dim", (0.46, 0.57, 0.80), 0.42),
    ]
    # A tiny octahedron per star avoids a flat camera-facing card and keeps the
    # star shell inexpensive to render as one mesh object.
    template_faces = ((0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
                      (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5))
    for _ in range(count):
        z = rng.uniform(-1.0, 1.0)
        phi = rng.uniform(0.0, 2.0 * math.pi)
        radius_xy = math.sqrt(max(0.0, 1.0 - z * z))
        direction = Vector((radius_xy * math.cos(phi), radius_xy * math.sin(phi), z))
        center = direction * shell_radius
        helper = Vector((0.0, 0.0, 1.0)) if abs(direction.z) < 0.92 else Vector((0.0, 1.0, 0.0))
        axis_a = direction.cross(helper).normalized()
        axis_b = direction.cross(axis_a).normalized()
        size = rng.uniform(2.2, 6.5)
        depth = size * rng.uniform(0.35, 0.8)
        offsets = (axis_a * size, -axis_a * size, axis_b * size, -axis_b * size,
                   direction * depth, -direction * depth)
        first = len(verts)
        verts.extend(tuple(center + offset) for offset in offsets)
        faces.extend(tuple(first + i for i in face) for face in template_faces)
        material_ids.extend([rng.choices((0, 1, 2), weights=(0.46, 0.12, 0.42))[0]] * len(template_faces))

    mesh = bpy.data.meshes.new("Distant_Star_Shell_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.clear()
    for material in mats:
        mesh.materials.append(material)
    for polygon, material_id in zip(mesh.polygons, material_ids):
        polygon.material_index = material_id
    mesh.update()
    stars = bpy.data.objects.new("Distant_Star_Shell", mesh)
    scene.collection.objects.link(stars)
    stars.visible_shadow = False
    return stars


def configure_lighting(scene):
    for obj in list(scene.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)

    scene.world = scene.world or bpy.data.worlds.new("DeepSpace")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.0006, 0.0012, 0.004, 1.0)
    background.inputs["Strength"].default_value = 0.035

    sun_direction = Vector((0.57, -0.62, 0.54)).normalized()
    key_data = bpy.data.lights.new("Sunlight_Key", type="SUN")
    key_data.energy = 3.0
    key_data.angle = math.radians(0.53)
    key_data.color = (1.0, 0.94, 0.84)
    key = bpy.data.objects.new("Sunlight_Key", key_data)
    scene.collection.objects.link(key)
    key.rotation_mode = "QUATERNION"
    # A Sun light emits along its local -Z axis, so point that axis from the
    # assumed source direction toward the spacecraft.
    key.rotation_quaternion = (-sun_direction).to_track_quat("-Z", "Y")

    fill_data = bpy.data.lights.new("Earthshine_Fill_Assumption", type="SUN")
    # Increase the faint orbital fill slightly so shaded spacecraft faces stay
    # readable in the external cutaway, while the directional key still drives
    # the metallic highlights.
    fill_data.energy = 1.25
    fill_data.angle = math.radians(4.0)
    fill_data.color = (0.48, 0.62, 1.0)
    fill = bpy.data.objects.new("Earthshine_Fill_Assumption", fill_data)
    scene.collection.objects.link(fill)
    fill.rotation_mode = "QUATERNION"
    fill.rotation_quaternion = sun_direction.to_track_quat("-Z", "Y")


def make_camera(scene, rows, resolution_x: int, resolution_y: int):
    for obj in list(scene.objects):
        if obj.type == "CAMERA" and obj.name != "JUICE_NAVCAM1_Camera":
            bpy.data.objects.remove(obj, do_unlink=True)

    camera_data = bpy.data.cameras.new("Exterior_Fixed_Camera_30mm")
    camera_data.type = "PERSP"
    camera_data.lens = 30.0
    camera_data.sensor_width = 36.0
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.clip_start = 0.1
    camera_data.clip_end = 30000.0
    camera_data.dof.use_dof = False
    camera = bpy.data.objects.new("Exterior_Tracking_Camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    xs = [0.0, *(row["x_radial_m"] for row in rows)]
    ys = [0.0, *(row["y_along_track_m"] for row in rows)]
    center_x = (min(xs) + max(xs)) * 0.5
    center_y = (min(ys) + max(ys)) * 0.5
    span = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.30
    # The camera remains fixed above the LVLH plane. Fit the complete CW path
    # with margin so the stationary target and approaching tracker stay framed.
    distance = span * camera_data.lens / camera_data.sensor_width
    camera.location = (center_x, center_y, distance)
    camera.rotation_euler = (0.0, 0.0, 0.0)  # fixed nadir view along -Z
    return camera


def add_trajectory_trail(scene, rows):
    """Show the full reference path and reveal the traveled segment over time."""
    coordinates = [
        (row["x_radial_m"], row["y_along_track_m"], row["z_orbit_normal_m"] - 0.8, 1.0)
        for row in rows
    ]

    def make_path(name: str, bevel_depth: float, material):
        curve = bpy.data.curves.new(f"{name}_Curve", type="CURVE")
        curve.dimensions = "3D"
        curve.resolution_u = 1
        curve.bevel_depth = bevel_depth
        curve.bevel_resolution = 3
        spline = curve.splines.new("POLY")
        spline.points.add(len(coordinates) - 1)
        for point, coordinate in zip(spline.points, coordinates):
            point.co = coordinate
        path = bpy.data.objects.new(name, curve)
        scene.collection.objects.link(path)
        curve.materials.append(material)
        return path, curve

    make_path(
        "C_W_Approach_Path_Reference",
        0.34,
        emission_material("C_W_Path_Reference_Blue", (0.05, 0.28, 0.52), 0.16),
    )
    trail, curve = make_path(
        "C_W_Approach_Trail",
        0.60,
        emission_material("C_W_Trail_Cyan", (0.10, 0.62, 1.0), 0.35),
    )
    curve.bevel_factor_start = 0.0
    curve.bevel_factor_end = 0.0
    curve.keyframe_insert(data_path="bevel_factor_end", frame=1, group="CW Trail Reveal")
    curve.bevel_factor_end = 1.0
    curve.keyframe_insert(data_path="bevel_factor_end", frame=len(rows), group="CW Trail Reveal")
    if curve.animation_data and curve.animation_data.action:
        for fcurve in curve.animation_data.action.fcurves:
            for key in fcurve.keyframe_points:
                key.interpolation = "LINEAR"
    return trail


def add_tracking_labels(scene, rows, mild_dynamics: bool):
    """Attach readable camera-facing labels near each spacecraft."""
    material = emission_material("Spacecraft_View_Labels", (0.88, 0.94, 1.0), 0.38)

    def make_label(name: str, text: str, size: float, align_x: str):
        font = bpy.data.curves.new(name, type="FONT")
        font.body = text
        font.size = size
        font.align_x = align_x
        font.align_y = "CENTER"
        label = bpy.data.objects.new(name, font)
        scene.collection.objects.link(label)
        font.materials.append(material)
        return label

    tracker_label = make_label("JUICE_Tracker_Label", "JUICE TRACKER", 8.0, "CENTER")
    target_text = "OSIRIS TARGET  |  DRIFT + SPIN" if mild_dynamics else "OSIRIS TARGET  |  FIXED"
    target_label = make_label("OSIRIS_Target_Label", target_text, 8.0, "LEFT")
    for index, row in enumerate(rows):
        tracker_label.location = (
            row["x_radial_m"],
            row["y_along_track_m"] - 22.0,
            row["z_orbit_normal_m"] + 5.0,
        )
        tracker_label.keyframe_insert(data_path="location", frame=index + 1, group="Tracker Label")
    for fcurve in tracker_label.animation_data.action.fcurves:
        for key in fcurve.keyframe_points:
            key.interpolation = "LINEAR"
    for index, row in enumerate(rows):
        offset, _ = target_offset_and_rotation(row["time_s"], mild_dynamics)
        target_label.location = (10.0 + offset.x, -10.0 + offset.y, 5.0 + offset.z)
        target_label.keyframe_insert(data_path="location", frame=index + 1, group="Target Drift Label")
    for fcurve in target_label.animation_data.action.fcurves:
        for key in fcurve.keyframe_points:
            key.interpolation = "LINEAR"
    return tracker_label, target_label


def orient_observer(observer, mount, camera, row, target_position):
    position = Vector((row["x_radial_m"], row["y_along_track_m"], row["z_orbit_normal_m"]))
    mount_rotation = mount.rotation_quaternion.copy()
    optical_point_body = mount.location + mount_rotation @ camera.location
    desired_camera_rotation = Quaternion((1.0, 0.0, 0.0, 0.0))
    for _ in range(6):
        body_rotation = desired_camera_rotation @ mount_rotation.inverted()
        camera_position = position + body_rotation @ optical_point_body
        direction = (target_position - camera_position).normalized()
        desired_camera_rotation = direction.to_track_quat("Z", "Y")
    body_rotation = desired_camera_rotation @ mount_rotation.inverted()
    return position, body_rotation


def animate_roots(scene, observer, target, mount, navcam, rows, mild_dynamics: bool):
    for obj in (observer, target, navcam):
        if obj.animation_data:
            obj.animation_data_clear()
    target.location = (0.0, 0.0, 0.0)
    target.rotation_mode = "QUATERNION"
    target.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
    previous_rotation = None
    for index, row in enumerate(rows):
        target_offset, target_rotation = target_offset_and_rotation(row["time_s"], mild_dynamics)
        position, rotation = orient_observer(observer, mount, navcam, row, target_offset)
        if previous_rotation is not None and previous_rotation.dot(rotation) < 0:
            rotation = Quaternion((-rotation.w, -rotation.x, -rotation.y, -rotation.z))
        observer.location = position
        observer.rotation_mode = "QUATERNION"
        observer.rotation_quaternion = rotation
        frame = index + 1
        observer.keyframe_insert(data_path="location", frame=frame, group="C-W Relative Position")
        observer.keyframe_insert(data_path="rotation_quaternion", frame=frame, group="NAVCAM Target Pointing Attitude")
        target.location = target_offset
        target.rotation_quaternion = target_rotation
        target.keyframe_insert(data_path="location", frame=frame, group="Mild LVLH Target Drift")
        target.keyframe_insert(data_path="rotation_quaternion", frame=frame, group="Mild Target Spin")
        previous_rotation = rotation.copy()

    for obj in (observer, target):
        if obj.animation_data and obj.animation_data.action:
            for fcurve in obj.animation_data.action.fcurves:
                for point in fcurve.keyframe_points:
                    point.interpolation = "LINEAR"
    scene.frame_start = 1
    scene.frame_end = len(rows)
    scene.render.fps = 25
    scene.render.fps_base = 1.0


def configure_render(scene, resolution_x: int, resolution_y: int):
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 48
    scene.render.resolution_x = resolution_x
    scene.render.resolution_y = resolution_y
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 2.6
    scene.view_settings.gamma = 1.0
    scene.render.use_motion_blur = False
    # Setting FFMPEG after its options resets the container to MKV in Blender.
    # Set the output type first, then set the MPEG-4 container and H.264 codec.
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"


def main():
    args = arguments()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = args.output_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    # The input Blend is the saved, packed, part-specific weathered spacecraft
    # scene. Never overwrite it: this creates a separate animated deliverable.
    if bpy.data.filepath and Path(bpy.data.filepath).resolve() != SOURCE_BLEND.resolve():
        print(f"Using already-open scene: {bpy.data.filepath}", flush=True)
    observer = bpy.data.objects.get("JUICE_Observer_Frame")
    target = bpy.data.objects.get("Osiris_Target_Frame")
    mount = bpy.data.objects.get("JUICE_NAVCAM1_Mount")
    navcam = bpy.data.objects.get("JUICE_NAVCAM1_Camera")
    if not all((observer, target, mount, navcam)):
        raise RuntimeError("Expected JUICE and Osiris roots and NAVCAM-1 are missing from the source scene")
    if sum(1 for obj in bpy.data.objects if obj.type == "MESH" and top_level_root(obj) is observer) < 5:
        raise RuntimeError("The JUICE observer model does not contain the expected spacecraft meshes")
    if sum(1 for obj in bpy.data.objects if obj.type == "MESH" and top_level_root(obj) is target) < 20:
        raise RuntimeError("The Osiris target model does not contain the expected spacecraft meshes")

    # The material QA scene intentionally hid the OSIRIS target meshes. Restore
    # both spacecraft geometry for the exterior animation render.
    for obj in bpy.data.objects:
        if obj.type == "MESH" and top_level_root(obj) in (observer, target):
            obj.hide_render = False
            obj.hide_viewport = False
            obj.hide_set(False)

    trajectory = args.trajectory.resolve()
    rows = read_trajectory(trajectory)
    # Remove old schematic path geometry, retaining only the physical spacecraft.
    for obj in list(bpy.data.objects):
        if obj.name.startswith("C-W_Reference_Path"):
            bpy.data.objects.remove(obj, do_unlink=True)
    configure_lighting(bpy.context.scene)
    add_distant_stars(bpy.context.scene)
    camera = make_camera(bpy.context.scene, rows, args.resolution_x, args.resolution_y)
    trail = add_trajectory_trail(bpy.context.scene, rows)
    add_tracking_labels(bpy.context.scene, rows, args.mild_dynamics)
    scene = bpy.context.scene
    # The imported meshes already use meters. Retain their individual
    # dimensions on the same scale as the trajectory.
    observer.scale = (1.0, 1.0, 1.0)
    target.scale = (1.0, 1.0, 1.0)
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    animate_roots(scene, observer, target, mount, navcam, rows, args.mild_dynamics)
    configure_render(scene, args.resolution_x, args.resolution_y)
    scene.camera = camera
    scene.render.filepath = str(args.output_dir / "juice_osiris_cw_real_approach.mp4")
    scene.frame_set(1)

    blend_path = args.output_dir / "juice_osiris_cw_real_approach.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    first = rows[0]
    last = rows[-1]
    metadata = {
        "scenario_status": "Hypothetical rendering scenario; JUICE and OSIRIS-REx did not fly this rendezvous",
        "render_style": "Exterior camera view of two textured spacecraft models under directional sunlight and faint Earthshine fill",
        "observer_model": "ESA/SOC simplified JUICE CAD with the baked 04 deep-oxidized-service materials",
        "target_model": "Local Osiris PBR Blend model",
        "trajectory_model": "Relative-motion trajectory sampled from the selected C-W case",
        "trajectory_csv": str(trajectory),
        "relative_frame_axes": "x radial outward, y along-track, z orbit normal; LVLH frame follows the nominal target orbit",
        "reference_orbit": "Assumed circular Earth orbit at 500 km altitude; mean motion 0.0011085083403 rad/s",
        "relative_range_start_m": perturbed_range(first, args.mild_dynamics),
        "relative_range_end_m": perturbed_range(last, args.mild_dynamics),
        "angular_sweep_deg": last["theta_deg"] - first["theta_deg"],
        "physical_duration_s": last["time_s"] - first["time_s"],
        "sample_interval_s": rows[1]["time_s"] - rows[0]["time_s"],
        "frame_count": len(rows),
        "playback_fps": scene.render.fps,
        "video_duration_s": len(rows) / scene.render.fps,
        "resolution_px": [args.resolution_x, args.resolution_y],
        "external_camera": "Fixed virtual camera above the nominal LVLH plane; JUICE follows the nominal C-W path while OSIRIS may drift slightly from the LVLH origin",
        "mild_target_dynamics": {
            "enabled": args.mild_dynamics,
            "along_track_acceleration_m_s2": TARGET_DRIFT_ACCEL_M_S2 if args.mild_dynamics else 0.0,
            "along_track_offset_end_m": 0.5 * TARGET_DRIFT_ACCEL_M_S2 * last["time_s"] ** 2 if args.mild_dynamics else 0.0,
            "spin_axis": "LVLH orbit normal (+Z)",
            "spin_rate_deg_s": TARGET_SPIN_RATE_DEG_S if args.mild_dynamics else 0.0,
            "spin_angle_end_deg": TARGET_SPIN_RATE_DEG_S * last["time_s"] if args.mild_dynamics else 0.0,
            "interpretation": "Illustrative sensitivity case; perturbation values are assumptions, not measured spacecraft telemetry",
        },
        "trajectory_visualization": "Cyan emissive trail progressively reveals the traversed tracker path; rendered guide, not a physical object",
        "overview_model_scale_factor": 1.0,
        "overview_scale_note": "Both spacecraft use their original meter-scale geometry in the same scene units as the trajectory.",
        "exposure_ev": scene.view_settings.exposure,
        "fill_light_energy": bpy.data.objects["Earthshine_Fill_Assumption"].data.energy,
        "active_camera_in_blend": camera.name,
        "blend": str(blend_path),
        "video": str(args.output_dir / "juice_osiris_cw_real_approach.mp4"),
        "source_blend": str(SOURCE_BLEND),
    }
    manifest_path = args.output_dir / "render_manifest.json"
    manifest_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)

    if args.preview:
        scene.render.image_settings.file_format = "PNG"
        preview_frames = sorted(set((1, (len(rows) + 1) // 2, len(rows))))
        for frame in preview_frames:
            scene.frame_set(frame)
            scene.render.filepath = str(preview_dir / f"cw_approach_{frame:04d}.png")
            bpy.ops.render.render(write_still=True)
            print(f"Rendered preview {frame}/{len(rows)}", flush=True)
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.filepath = metadata["video"]
        scene.frame_set(1)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    if args.render_video:
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.filepath = metadata["video"]
        scene.frame_set(1)
        bpy.ops.render.render(animation=True)
        print(f"Rendered video: {metadata['video']}", flush=True)


if __name__ == "__main__":
    main()
