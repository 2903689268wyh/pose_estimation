"""Generate a camera-FOV-aware, smooth forced-CW approach sequence.

This creates a hypothetical Earth-LEO trajectory for sequential rendering. It
is not JUICE flight data. The reference path is a smooth inward spiral and
the required acceleration is recovered from the forced C-W equations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "juice_osiris_cw_smooth_spiral_v2"
EARTH_RADIUS_M = 6_371_000.0
EARTH_MU_M3_S2 = 3.986004418e14
CAMERA_FOV_DEG = 4.0
TARGET_WIDTH_M = 4.83982


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--duration-s", type=float, default=5400.0)
    parser.add_argument("--samples", type=int, default=601)
    parser.add_argument("--start-range-m", type=float, default=300.0)
    parser.add_argument("--end-range-m", type=float, default=80.0)
    parser.add_argument("--sweep-deg", type=float, default=220.0)
    parser.add_argument("--reference-altitude-m", type=float, default=500_000.0)
    parser.add_argument("--observer-mass-kg", type=float, default=2420.0)
    parser.add_argument("--target-mass-kg", type=float, default=880.0)
    parser.add_argument("--assumed-thrust-limit-n", type=float, default=5.0)
    return parser.parse_args()


def smoothstep5(q: float) -> tuple[float, float, float]:
    """Return quintic smoothstep and its first two derivatives by q."""
    s = 10.0 * q**3 - 15.0 * q**4 + 6.0 * q**5
    ds = 30.0 * q**2 - 60.0 * q**3 + 30.0 * q**4
    dds = 60.0 * q - 180.0 * q**2 + 120.0 * q**3
    return s, ds, dds


def make_rows(args: argparse.Namespace) -> tuple[list[dict[str, float]], float, float]:
    orbit_radius = EARTH_RADIUS_M + args.reference_altitude_m
    n = math.sqrt(EARTH_MU_M3_S2 / orbit_radius**3)
    duration = args.duration_s
    sweep = math.radians(args.sweep_deg)
    dt = duration / (args.samples - 1)
    rows: list[dict[str, float]] = []

    for index in range(args.samples):
        q = index / (args.samples - 1)
        t = duration * q
        s, ds_dq, dds_dq2 = smoothstep5(q)
        sd = ds_dq / duration
        sdd = dds_dq2 / duration**2

        radius = args.start_range_m + (args.end_range_m - args.start_range_m) * s
        radius_dot = (args.end_range_m - args.start_range_m) * sd
        radius_ddot = (args.end_range_m - args.start_range_m) * sdd
        theta = sweep * s
        theta_dot = sweep * sd
        theta_ddot = sweep * sdd

        c, sn = math.cos(theta), math.sin(theta)
        x, y, z = radius * c, radius * sn, 0.0
        vx = radius_dot * c - radius * theta_dot * sn
        vy = radius_dot * sn + radius * theta_dot * c
        vz = 0.0
        ax = (radius_ddot - radius * theta_dot**2) * c - (
            2.0 * radius_dot * theta_dot + radius * theta_ddot
        ) * sn
        ay = (radius_ddot - radius * theta_dot**2) * sn + (
            2.0 * radius_dot * theta_dot + radius * theta_ddot
        ) * c
        az = 0.0

        # Inverse dynamics for forced C-W in the target LVLH frame.
        ux = ax - 2.0 * n * vy - 3.0 * n**2 * x
        uy = ay + 2.0 * n * vx
        uz = az + n**2 * z
        acceleration = math.sqrt(ux**2 + uy**2 + uz**2)
        fx, fy, fz = (
            args.observer_mass_kg * ux,
            args.observer_mass_kg * uy,
            args.observer_mass_kg * uz,
        )
        thrust = math.sqrt(fx**2 + fy**2 + fz**2)

        # Compose target and chaser trajectories into one assumed Earth-centered
        # inertial frame. LVLH x/y components rotate with the circular target orbit.
        phase = n * t
        er = (math.cos(phase), math.sin(phase), 0.0)
        et = (-math.sin(phase), math.cos(phase), 0.0)
        target_eci = tuple(orbit_radius * component for component in er)
        target_eci_v = tuple(n * orbit_radius * component for component in et)
        rel_eci = tuple(x * er[j] + y * et[j] + z * (1.0 if j == 2 else 0.0) for j in range(3))
        # The C-W velocities are derivatives of rotating LVLH components.
        rel_eci_v = tuple(
            (vx - n * y) * er[j] + (vy + n * x) * et[j] + vz * (1.0 if j == 2 else 0.0)
            for j in range(3)
        )
        observer_eci = tuple(target_eci[j] + rel_eci[j] for j in range(3))
        observer_eci_v = tuple(target_eci_v[j] + rel_eci_v[j] for j in range(3))
        rows.append({
            "frame_index": index,
            "time_s": t,
            "range_m": radius,
            "theta_deg": math.degrees(theta),
            "x_radial_m": x,
            "y_along_track_m": y,
            "z_orbit_normal_m": z,
            "vx_m_s": vx,
            "vy_m_s": vy,
            "vz_m_s": vz,
            "control_ax_m_s2": ux,
            "control_ay_m_s2": uy,
            "control_az_m_s2": uz,
            "thrust_fx_N": fx,
            "thrust_fy_N": fy,
            "thrust_fz_N": fz,
            "thrust_magnitude_N": thrust,
            "required_acceleration_m_s2": acceleration,
            "target_x_eci_m": target_eci[0],
            "target_y_eci_m": target_eci[1],
            "target_z_eci_m": target_eci[2],
            "target_vx_eci_m_s": target_eci_v[0],
            "target_vy_eci_m_s": target_eci_v[1],
            "target_vz_eci_m_s": target_eci_v[2],
            "observer_x_eci_m": observer_eci[0],
            "observer_y_eci_m": observer_eci[1],
            "observer_z_eci_m": observer_eci[2],
            "observer_vx_eci_m_s": observer_eci_v[0],
            "observer_vy_eci_m_s": observer_eci_v[1],
            "observer_vz_eci_m_s": observer_eci_v[2],
        })

    return rows, n, dt


def trapezoid_integral(values: list[float], dt: float) -> float:
    return sum((values[i - 1] + values[i]) * 0.5 * dt for i in range(1, len(values)))


def write_plot(rows: list[dict[str, float]], path: Path) -> None:
    x = [row["x_radial_m"] for row in rows]
    y = [row["y_along_track_m"] for row in rows]
    ranges = [row["range_m"] for row in rows]
    fig, ax = plt.subplots(figsize=(8.5, 7.2), constrained_layout=True)
    points = ax.scatter(x, y, c=ranges, cmap="viridis_r", s=9, linewidths=0)
    ax.plot(x, y, color="#173a66", linewidth=0.9, alpha=0.65)
    ax.scatter([x[0], x[-1]], [y[0], y[-1]], c=["#ff7f0e", "#d62728"], s=48, zorder=4)
    ax.annotate(f"start {ranges[0]:g} m", (x[0], y[0]), xytext=(8, 10), textcoords="offset points")
    ax.annotate(f"end {ranges[-1]:g} m", (x[-1], y[-1]), xytext=(8, -16), textcoords="offset points")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("LVLH x: radial outward (m)")
    ax.set_ylabel("LVLH y: along-track (m)")
    sweep = rows[-1]["theta_deg"] - rows[0]["theta_deg"]
    ax.set_title(f"Smooth controlled C-W approach: {ranges[0]:g} m to {ranges[-1]:g} m, {sweep:g}° sweep")
    ax.grid(True, alpha=0.25)
    fig.colorbar(points, ax=ax, label="Target-observer range (m)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.samples < 2 or args.duration_s <= 0:
        raise ValueError("Duration must be positive and at least two samples are required")
    if not (args.start_range_m > args.end_range_m > 0):
        raise ValueError("Approach requires start range > end range > 0")
    if args.end_range_m < TARGET_WIDTH_M / (2.0 * math.tan(math.radians(CAMERA_FOV_DEG / 2.0))):
        raise ValueError("End range clips the full Osiris model in the JUICE 4-degree camera FOV")
    if min(args.observer_mass_kg, args.target_mass_kg, args.assumed_thrust_limit_n) <= 0:
        raise ValueError("Masses and assumed thrust limit must be positive")

    rows, n, dt = make_rows(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "trajectory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    peak_acc = max(row["required_acceleration_m_s2"] for row in rows)
    peak_thrust = max(row["thrust_magnitude_N"] for row in rows)
    delta_v = trapezoid_integral([row["required_acceleration_m_s2"] for row in rows], dt)
    full_fov_min_range = TARGET_WIDTH_M / (2.0 * math.tan(math.radians(CAMERA_FOV_DEG / 2.0)))
    metadata = {
        "protocol": "osiris_juice_official_navcam_smooth_cw_approach_v2",
        "scenario_status": "hypothetical LEO rendering scenario; not a JUICE, OSIRIS-REx, or PRISMA flown trajectory",
        "target": {
            "model": "local Osiris PBR blend",
            "assumed_mass_kg": args.target_mass_kg,
            "attitude": "fixed in target LVLH frame for the baseline sequence",
            "render_reference_frame": "mesh AABB center, axes aligned with LVLH at t=0",
            "measured_mesh_dimensions_m": [1.3760, TARGET_WIDTH_M, 1.5317],
            "mass_reference": "OSIRIS-REx dry-mass value used only as an assumption; local model identity must be confirmed before physical interpretation",
        },
        "observer": {
            "model": "ESA/SOC simplified JUICE CAD with NAVCAM-1",
            "assumed_mass_kg": args.observer_mass_kg,
            "mass_reference": "JUICE dry-mass reference; JUICE is used as an official visual asset, not as the actual mission chaser in this LEO scenario",
            "official_model_reference": "https://juicesoc.esac.esa.int/help/82_spacecraft_model.html",
            "camera": {
                "name": "JUICE_NAVCAM-1",
                "frame": "JUICE_SPACECRAFT",
                "mount_position_m": [0.902, -0.424, 3.364],
                "boresight_in_camera_frame": [0.0, 0.0, 1.0],
                "fov_deg": [CAMERA_FOV_DEG, CAMERA_FOV_DEG],
                "resolution_px": [1024, 1024],
                "kernel_orientation_euler_deg_xyz": [0.00711, -0.17869, -0.14404],
                "instrument_kernel": "assets/juice_official_spice/kernels/juice_navcam_v02.ti",
                "frame_kernel": "assets/juice_official_spice/kernels/juice_v46.tf",
            },
        },
        "dynamics": {
            "model": "forced Clohessy-Wiltshire relative translation",
            "target_reference_orbit": "assumed circular Earth orbit",
            "reference_altitude_m": args.reference_altitude_m,
            "target_absolute_trajectory": "Earth-centered inertial circular orbit; phase 0 at (Earth radius + altitude, 0, 0) at t=0",
            "observer_absolute_trajectory": "target absolute state plus LVLH-relative C-W position and velocity rotated into the same inertial frame",
            "inertial_frame": "assumed Earth-centered inertial frame with the target orbit in the XY plane",
            "mean_motion_rad_s": n,
            "orbital_period_s": 2.0 * math.pi / n,
            "relative_axes": "x radial outward, y along-track, z orbit normal",
            "target_gravity_included": False,
            "target_mass_effect": "target mass does not enter first-order linear C-W equations; retained as scenario metadata",
        },
        "trajectory": {
            "type": "smooth quintic range-and-angle schedule with inverse forced-C-W control",
            "duration_s": args.duration_s,
            "sample_count": args.samples,
            "sample_interval_s": dt,
            "start_range_m": args.start_range_m,
            "end_range_m": args.end_range_m,
            "angular_sweep_deg": args.sweep_deg,
            "range_and_angle_profile": "quintic smoothstep 10q^3 - 15q^4 + 6q^5; zero relative velocity at both ends",
            "peak_required_acceleration_m_s2": peak_acc,
            "peak_required_thrust_n": peak_thrust,
            "assumed_thrust_limit_n": args.assumed_thrust_limit_n,
            "thrust_limit_satisfied": peak_thrust <= args.assumed_thrust_limit_n,
            "integrated_delta_v_m_s": delta_v,
            "camera_full_target_min_range_m_at_4deg": full_fov_min_range,
        },
        "rendering": {
            "engine": "Blender Eevee",
            "frame_order": "chronological; one image per trajectory sample",
            "frame_time_labels": "physical sample times in seconds; encoded image/video playback is not mission real time",
            "target_blend": "Osiris_真实材质实验基准包_v1_20261102/01_三维模型/Osiris_整星_PBR纹理版.blend",
            "observer_components": [
                "juice_sc_bus_v07.obj",
                "juice_sc_samy_v02.obj",
                "juice_sc_sapy_v02.obj",
                "juice_sc_navcam1_v01.obj",
            ],
            "camera_intrinsics": "derived from official 4-degree square FOV and 1024-pixel image; verify final Blender calibration against the exact NAIF IK",
            "lighting": "single sun key with low-level ambient fill; no Earth limb or Earth albedo geometry in this baseline",
        },
    }
    metadata_path = args.output_dir / "assumptions.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_path = args.output_dir / "trajectory_profile.png"
    write_plot(rows, plot_path)

    summary = {
        "trajectory_csv": str(csv_path),
        "assumptions_json": str(metadata_path),
        "trajectory_plot": str(plot_path),
        "samples": len(rows),
        "frame_interval_s": dt,
        "range_m": [rows[0]["range_m"], rows[-1]["range_m"]],
        "sweep_deg": args.sweep_deg,
        "peak_thrust_n": peak_thrust,
        "assumed_thrust_limit_n": args.assumed_thrust_limit_n,
        "thrust_limit_satisfied": peak_thrust <= args.assumed_thrust_limit_n,
        "delta_v_m_s": delta_v,
        "camera_min_full_target_range_m": full_fov_min_range,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
