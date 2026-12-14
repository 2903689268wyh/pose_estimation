"""Generate three illustrative C-W trajectory cases for the JUICE/OSIRIS scene.

Writes one trajectory.csv and assumptions.json per case. All CSV quantities
use SI units except for the unwrapped in-plane azimuth in degrees. Impulses are
recorded as instantaneous velocity changes in JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Callable
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "juice_osiris_cw_comparison_cases"
EARTH_RADIUS_M = 6_371_000.0
EARTH_MU_M3_S2 = 3.986004418e14
REFERENCE_ALTITUDE_M = 500_000.0
ORBIT_RADIUS_M = EARTH_RADIUS_M + REFERENCE_ALTITUDE_M
MEAN_MOTION_RAD_S = math.sqrt(EARTH_MU_M3_S2 / ORBIT_RADIUS_M**3)
OBSERVER_MASS_KG = 2420.0
ASSUMED_THRUST_LIMIT_N = 5.0

Vector3 = tuple[float, float, float]
TrajectoryState = tuple[Vector3, Vector3, Vector3]
SampleFunction = Callable[[float], TrajectoryState]
ZERO = (0.0, 0.0, 0.0)


def coast_state(time_s: float, position: Vector3, velocity: Vector3) -> TrajectoryState:
    """Propagate the unforced C-W solution in radial, along-track, normal axes."""
    n = MEAN_MOTION_RAD_S
    x, y, z = position
    vx, vy, vz = velocity
    nt = n * time_s
    c, s = math.cos(nt), math.sin(nt)
    return (
        (
            (4.0 - 3.0 * c) * x + s / n * vx + 2.0 * (1.0 - c) / n * vy,
            6.0 * (s - nt) * x + y - 2.0 * (1.0 - c) / n * vx + (4.0 * s - 3.0 * nt) / n * vy,
            c * z + s / n * vz,
        ),
        (
            3.0 * n * s * x + c * vx + 2.0 * s * vy,
            6.0 * n * (c - 1.0) * x - 2.0 * s * vx + (4.0 * c - 3.0) * vy,
            -n * s * z + c * vz,
        ),
        ZERO,
    )


def sample_rows(duration_s: float, samples: int, evaluate: SampleFunction) -> list[dict]:
    rows = []
    previous_angle = None
    n = MEAN_MOTION_RAD_S
    for index in range(samples):
        time_s = duration_s * index / (samples - 1)
        position, velocity, control = evaluate(time_s)
        x, y, z = position
        vx, vy, vz = velocity
        ux, uy, uz = control
        angle = math.degrees(math.atan2(y, x))
        if previous_angle is not None:
            angle = previous_angle + math.remainder(angle - previous_angle, 360.0)
        previous_angle = angle

        c, s = math.cos(n * time_s), math.sin(n * time_s)
        # Inertial velocity includes the rotation of the LVLH basis.
        target_px, target_py = ORBIT_RADIUS_M * c, ORBIT_RADIUS_M * s
        target_vx, target_vy = -n * target_py, n * target_px
        rotating_vx, rotating_vy = vx - n * y, vy + n * x
        rows.append({
            "frame_index": index,
            "time_s": time_s,
            "range_m": math.hypot(*position),
            "theta_deg": angle,
            "x_radial_m": x,
            "y_along_track_m": y,
            "z_orbit_normal_m": z,
            "vx_m_s": vx,
            "vy_m_s": vy,
            "vz_m_s": vz,
            "control_ax_m_s2": ux,
            "control_ay_m_s2": uy,
            "control_az_m_s2": uz,
            "thrust_fx_N": OBSERVER_MASS_KG * ux,
            "thrust_fy_N": OBSERVER_MASS_KG * uy,
            "thrust_fz_N": OBSERVER_MASS_KG * uz,
            "thrust_magnitude_N": OBSERVER_MASS_KG * math.hypot(*control),
            "required_acceleration_m_s2": math.hypot(*control),
            "target_x_eci_m": target_px,
            "target_y_eci_m": target_py,
            "target_z_eci_m": 0.0,
            "target_vx_eci_m_s": target_vx,
            "target_vy_eci_m_s": target_vy,
            "target_vz_eci_m_s": 0.0,
            "observer_x_eci_m": target_px + c * x - s * y,
            "observer_y_eci_m": target_py + s * x + c * y,
            "observer_z_eci_m": z,
            "observer_vx_eci_m_s": target_vx + c * rotating_vx - s * rotating_vy,
            "observer_vy_eci_m_s": target_vy + s * rotating_vx + c * rotating_vy,
            "observer_vz_eci_m_s": vz,
        })
    return rows


def free_drift(samples: int) -> tuple[list[dict], dict]:
    n = MEAN_MOTION_RAD_S
    position = (100.0, 35.0, 0.0)
    along_track_velocity_bias = 0.002
    velocity = (0.0, -2.0 * n * position[0] + along_track_velocity_bias, 0.0)
    duration = 2.0 * math.pi / n
    rows = sample_rows(duration, samples, lambda t: coast_state(t, position, velocity))
    return rows, {
        "type": "free C-W drift",
        "range_behavior": "Nonmonotonic over one reference orbit",
        "initial_position_lvlh_m": position,
        "initial_velocity_lvlh_m_s": velocity,
        "initial_along_track_velocity_offset_from_periodic_solution_m_s": along_track_velocity_bias,
        "control_description": "No maneuver during the sampled interval. A small initial along-track velocity bias introduces a secular along-track drift.",
        "burn_events": [],
    }


def two_impulse(samples: int) -> tuple[list[dict], dict]:
    duration = 1800.0
    departure = (300.0, 0.0, 0.0)
    destination = (-80.0, -60.0, 0.0)
    predicted, _, _ = coast_state(duration, departure, ZERO)
    # Columns of the planar C-W position-from-initial-velocity block.
    a_x, a_y, _ = coast_state(duration, ZERO, (1.0, 0.0, 0.0))[0]
    b_x, b_y, _ = coast_state(duration, ZERO, (0.0, 1.0, 0.0))[0]
    dx, dy = destination[0] - predicted[0], destination[1] - predicted[1]
    determinant = a_x * b_y - b_x * a_y
    if abs(determinant) < 1.0e-8:
        raise ValueError("Selected transfer time makes the C-W position-to-velocity solve singular")
    departure_velocity = (
        (dx * b_y - b_x * dy) / determinant,
        (a_x * dy - dx * a_y) / determinant,
        0.0,
    )
    _, arrival_velocity, _ = coast_state(duration, departure, departure_velocity)
    arrival_correction = tuple(-component for component in arrival_velocity)
    rows = sample_rows(duration, samples, lambda t: coast_state(t, departure, departure_velocity))
    return rows, {
        "type": "two-impulse C-W position transfer",
        "range_behavior": "Decreasing for these endpoints and transfer time",
        "initial_position_lvlh_m": departure,
        "final_position_lvlh_m": destination,
        "control_description": "Unforced coast between departure and arrival impulses. CSV endpoint velocities are the departure velocity after the first impulse and the arrival velocity before the final impulse. Continuous acceleration and thrust columns exclude impulses.",
        "burn_events": [
            {
                "time_s": 0.0,
                "velocity_before_lvlh_m_s": ZERO,
                "delta_v_lvlh_m_s": departure_velocity,
                "delta_v_magnitude_m_s": math.hypot(*departure_velocity),
                "velocity_after_lvlh_m_s": departure_velocity,
            },
            {
                "time_s": duration,
                "velocity_before_lvlh_m_s": arrival_velocity,
                "delta_v_lvlh_m_s": arrival_correction,
                "delta_v_magnitude_m_s": math.hypot(*arrival_correction),
                "velocity_after_lvlh_m_s": ZERO,
            },
        ],
    }


def quintic_schedule(time_s: float, duration_s: float) -> tuple[float, float, float]:
    """Return the quintic phase and its first and second time derivatives."""
    q = time_s / duration_s
    return (
        q**3 * (10.0 + q * (-15.0 + 6.0 * q)),
        30.0 * q**2 * (1.0 - q)**2 / duration_s,
        60.0 * q * (1.0 - q) * (1.0 - 2.0 * q) / duration_s**2,
    )


def approach_flyaround(samples: int) -> tuple[list[dict], dict]:
    approach_time = 1800.0
    flyaround_time = 5400.0
    start_radius = 300.0
    hold_radius = 110.0
    sweep = -2.0 * math.pi

    def evaluate(time_s: float) -> TrajectoryState:
        if time_s <= approach_time:
            s, sd, sdd = quintic_schedule(time_s, approach_time)
            radius_delta = hold_radius - start_radius
            radius = start_radius + radius_delta * s
            rd, rdd = radius_delta * sd, radius_delta * sdd
            angle, ad, add = ZERO
        else:
            s, sd, sdd = quintic_schedule(time_s - approach_time, flyaround_time)
            radius, rd, rdd = hold_radius, 0.0, 0.0
            angle, ad, add = sweep * s, sweep * sd, sweep * sdd
        c, s = math.cos(angle), math.sin(angle)
        x, y = radius * c, radius * s
        vx, vy = rd * c - radius * ad * s, rd * s + radius * ad * c
        radial_acceleration = rdd - radius * ad**2
        tangential_acceleration = 2.0 * rd * ad + radius * add
        ax = radial_acceleration * c - tangential_acceleration * s
        ay = radial_acceleration * s + tangential_acceleration * c
        n = MEAN_MOTION_RAD_S
        control = (ax - 2.0 * n * vy - 3.0 * n**2 * x, ay + 2.0 * n * vx, 0.0)
        return (x, y, 0.0), (vx, vy, 0.0), control

    rows = sample_rows(approach_time + flyaround_time, samples, evaluate)
    return rows, {
        "type": "continuous forced C-W approach and hold-range flyaround",
        "range_behavior": "Decreasing during approach, then constant while the line of sight sweeps one revolution",
        "approach_duration_s": approach_time,
        "flyaround_duration_s": flyaround_time,
        "flyaround_radius_m": hold_radius,
        "flyaround_sweep_deg": math.degrees(sweep),
        "control_description": "Quintic radial approach and quintic azimuth sweep joined with continuous position, velocity and acceleration. Continuous thrust comes from inverse C-W dynamics.",
        "burn_events": [],
    }


def write_case(output: Path, rows: list[dict], description: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "trajectory.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    continuous_delta_v = sum(
        0.5
        * (current["required_acceleration_m_s2"] + following["required_acceleration_m_s2"])
        * (following["time_s"] - current["time_s"])
        for current, following in zip(rows, rows[1:])
    )
    impulsive_delta_v = sum(event["delta_v_magnitude_m_s"] for event in description["burn_events"])
    range_values = [row["range_m"] for row in rows]
    peak_thrust = max(row["thrust_magnitude_N"] for row in rows)
    metadata = {
        "protocol": "juice_osiris_cw_comparison_cases_v1",
        "scenario_status": "Illustrative Earth-LEO simulation, not spacecraft flight data",
        "dynamics": {
            "model": "linear Clohessy-Wiltshire dynamics about a nominal circular target orbit",
            "relative_axes": "x radial outward, y along-track, z orbit normal",
            "reference_altitude_m": REFERENCE_ALTITUDE_M,
            "mean_motion_rad_s": MEAN_MOTION_RAD_S,
            "orbital_period_s": 2.0 * math.pi / MEAN_MOTION_RAD_S,
            "observer_assumed_mass_kg": OBSERVER_MASS_KG,
            "eci_note": "Nominal target follows the circular orbit in the ECI XY plane. Any later rendering perturbation is separate from this trajectory.",
        },
        "trajectory": {
            **description,
            "duration_s": rows[-1]["time_s"],
            "sample_count": len(rows),
            "sample_interval_s": rows[1]["time_s"] - rows[0]["time_s"],
            "start_range_m": range_values[0],
            "end_range_m": range_values[-1],
            "min_sampled_range_m": min(range_values),
            "max_sampled_range_m": max(range_values),
            "angular_sweep_deg": rows[-1]["theta_deg"] - rows[0]["theta_deg"],
            "peak_continuous_thrust_n": peak_thrust,
            "assumed_continuous_thrust_limit_n": ASSUMED_THRUST_LIMIT_N,
            "continuous_thrust_limit_satisfied": peak_thrust <= ASSUMED_THRUST_LIMIT_N,
            "integrated_continuous_delta_v_m_s": continuous_delta_v,
            "total_impulsive_delta_v_m_s": impulsive_delta_v,
            "total_delta_v_m_s": continuous_delta_v + impulsive_delta_v,
        },
    }
    (output / "assumptions.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{output}: {len(rows)} samples, {range_values[0]:.1f} m to {range_values[-1]:.1f} m")


def main() -> None:
    cases = {"free_drift": free_drift, "two_impulse": two_impulse, "approach_flyaround": approach_flyaround}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--samples", type=int, default=601)
    parser.add_argument("--case", action="append", choices=cases, help="Generate only the specified case; repeat as needed")
    args = parser.parse_args()
    if args.samples < 17:
        parser.error("--samples must be at least 17 to resolve the complete flyaround")
    for name in args.case or cases:
        rows, description = cases[name](args.samples)
        write_case(args.output_dir / name, rows, description)


if __name__ == "__main__":
    main()
