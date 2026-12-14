"""Offline evaluation and failure attribution. Query labels stay here."""

import argparse
from collections import Counter
import csv
import itertools
import json
import os
from pathlib import Path

import numpy as np

GROUPS = ("B", "C_end2end", "C_fixed_B_top5")
FAILURES = ("correct_view_missing", "wrong_ranking", "local_matching_or_pnp_fail")


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def table(path, rows):
    with path.open("w", newline="") as stream:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def labels(directory):
    return {row["frame_index"]: np.array(row["target_to_camera_opencv"])
            for row in map(json.loads, (directory / "pose_labels.jsonl").read_text().splitlines())}


def tracker_poses(directory):
    units = load(directory / "video" / "scale.json")["meters_per_unit"]
    poses = {}
    for path in (directory / "track" / "ob_in_cam").glob("*.txt"):
        pose = np.loadtxt(path)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"Invalid BundleSDF pose: {path}")
        pose[:3, 3] *= units
        poses[int(path.stem)] = pose
    return poses


def error(pose, gt):
    relative = pose[:3, :3] @ gt[:3, :3].T
    rot = np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    return float(rot), float(np.linalg.norm(pose[:3, 3] - gt[:3, 3]) * 100)


def errors(poses, truth, indices, aligned=False):
    if aligned and 0 not in poses:
        return None
    fix = np.linalg.solve(poses[0], truth[0]) if aligned else np.eye(4)
    return {idx: error(poses[idx] @ fix, truth[idx]) if idx in poses else None for idx in indices}


def stats(value):
    if value is None:
        return {"status": "N/A", "reason": "frame_0_unsolved"}
    n = len(value)
    valid = [row for row in value.values() if row is not None]
    result = {"N": n, "solved": len(valid), "unsolved": n - len(valid), "unsolved_rate": (n - len(valid)) / n}
    for name, numbers in zip(("rotation_deg", "translation_cm"), np.array(valid).T if valid else [[], []]):
        for stat, function in (("mean", np.mean), ("median", np.median), ("p95", lambda x: np.percentile(x, 95))):
            result[f"{name}_{stat}"] = float(function(numbers)) if len(numbers) else None
    for limit in (10, 15):
        failed = [row is None or row[0] > limit for row in value.values()]
        result[f"over_{limit}_or_unsolved_count"] = sum(failed)
        result[f"over_{limit}_or_unsolved_rate"] = sum(failed) / n
        result[f"longest_over_{limit}_or_unsolved"] = max(
            (sum(1 for _ in run) for key, run in itertools.groupby(failed) if key), default=0)
    first = next((idx for idx, row in value.items() if row is None or row[0] > 10), None)
    recovered, start, consecutive = None, None, 0
    if first is not None:
        for idx, row in value.items():
            if idx <= first:
                continue
            consecutive = consecutive + 1 if row is not None and row[0] <= 5 else 0
            if consecutive == 5:
                start, recovered = idx - 4, idx
                break
    result.update({"first_failure": first, "recovery_start_frame": start, "recovery_confirmed_frame": recovered,
                   "recovery_frames": None if recovered is None else recovered - first,
                   "recovery_status": "no_failure" if first is None else
                   ("unrecovered" if recovered is None else "recovered")})
    return result


def direction(pose):
    camera = np.linalg.inv(pose)[:3, 3]
    return camera / np.linalg.norm(camera)


def diagnose(rows, truth, refs, indices):
    output = []
    for idx in indices:
        row = rows[str(idx)]
        gt = truth[idx]
        candidates = []
        for c in row["candidates"]:
            angle = float(np.degrees(np.arccos(np.clip(direction(gt) @ refs[c["reference_id"]], -1, 1))))
            estimated = np.array(c["pose"]) if c["pose"] is not None else None
            measured = error(estimated, gt) if estimated is not None else None
            candidates.append({**{k: v for k, v in c.items() if k != "pose"},
                               "view_angle_deg": angle, "rotation_error_deg": measured[0] if measured else None,
                               "translation_error_cm": measured[1] if measured else None})
        closest = min(c["view_angle_deg"] for c in candidates)
        oracle_good = [c["reference_id"] for c in candidates
                       if c["rotation_error_deg"] is not None and c["rotation_error_deg"] <= 10]
        selected = row["selected_reference"]
        measured = error(np.array(row["pose"]), gt) if row["pose"] is not None else None
        failed = measured is None or measured[0] > 10
        # A correct selectable solution is direct evidence of ranking failure.
        # Otherwise the 15-degree retrieval oracle isolates missing nearby views.
        cause = None
        if failed:
            cause = "wrong_ranking" if oracle_good else (
                "correct_view_missing" if closest >= 15 else "local_matching_or_pnp_fail")
        axis_angle = None
        if measured is not None and measured[0] >= 150:
            relative = np.asarray(row["pose"])[:3, :3] @ gt[:3, :3].T
            axis = np.linalg.eigh((relative + relative.T) / 2)[1][:, -1]
            sight = gt[:3, 3] / np.linalg.norm(gt[:3, 3])
            axis_angle = float(np.degrees(np.arccos(np.clip(abs(axis @ sight), 0, 1))))
        output.append({"frame": idx, "status": row["status"], "selected_reference": selected,
                       "rotation_error_deg": measured[0] if measured else None,
                       "translation_error_cm": measured[1] if measured else None,
                       "closest_view_deg": closest, "recall_15": closest < 15, "recall_30": closest < 30,
                       "oracle_good_candidates": oracle_good, "failure": cause,
                       "rotation_axis_to_optical_ray_deg": axis_angle, "candidates": candidates})
    return output


def diag_summary(rows):
    n = len(rows)
    failure = Counter(row["failure"] for row in rows if row["failure"])
    extreme = [row for row in rows if row["rotation_axis_to_optical_ray_deg"] is not None]
    extreme_counts = Counter(row["failure"] for row in extreme)
    return {"N": n, "recall_15": sum(row["recall_15"] for row in rows) / n,
            "recall_30": sum(row["recall_30"] for row in rows) / n,
            "failed": sum(failure.values()), "failure_counts": dict(failure),
            "failure_fraction_of_failures": {name: failure[name] / sum(failure.values())
                                            for name in FAILURES} if failure else {},
            "rotation_ge_150_count": len(extreme), "rotation_ge_150_causes": dict(extreme_counts),
            "rotation_ge_150_median_axis_to_optical_ray_deg": float(np.median(
                [row["rotation_axis_to_optical_ray_deg"] for row in extreme])) if extreme else None}


def figures(work, datasets, error_tracks, diag_rows):
    os.environ.setdefault("MPLCONFIGDIR", str(work / "cache" / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (work / "outputs" / "failure_cases").mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for col, domain in enumerate(("L0", "L4")):
        for group, values in error_tracks[domain].items():
            for axis, component, ylabel in ((axes[0, col], 0, "Rotation error (deg)"),
                                             (axes[1, col], 1, "Translation error (cm)")):
                y = [v[component] if v else np.nan for v in values.values()]
                axis.plot(list(values), y, lw=0.9, label=group)
                axis.set_ylabel(ylabel)
                axis.axvspan(312, 342, color="gray", alpha=0.10)
                if component == 0:
                    thresholds = [(i, row) for i, row in values.items() if row is None or row[0] > 10]
                    axis.scatter([i for i, _ in thresholds], [r[0] if r else 184 for _, r in thresholds],
                                 s=3, color="crimson", alpha=0.35)
        axes[0, col].axhline(10, linestyle=":", color="crimson", lw=0.7)
        axes[0, col].set_title(domain)
        axes[1, col].set_xlabel("Frame")
        axes[0, col].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(work / "outputs" / "error_curves_L0_L4.png", dpi=150)
    plt.close(fig)

    failures = [row for row in diag_rows if row["failure"] and row["group"] == "B"]
    failures.sort(key=lambda row: (row["rotation_error_deg"] or 0), reverse=True)
    chosen = []
    for name in FAILURES:
        example = next((row for row in failures if row["failure"] == name), None)
        if example:
            chosen.append(example)
    chosen.extend([row for row in failures if row not in chosen][:max(0, 3 - len(chosen))])
    for row in chosen:
        fig, axes = plt.subplots(2, 3, figsize=(11, 7))
        path = datasets[row["domain"]] / "frames" / f"frame_{row['frame']:06d}.png"
        axes.flat[0].imshow(plt.imread(path))
        axes.flat[0].set_title(f"{row['domain']} query {row['frame']}")
        for axis, c in zip(list(axes.flat)[1:], row["candidates"], strict=True):
            ref = c["reference_id"]
            axis.imshow(plt.imread(work / "ref_bank_48" / "frames" / f"frame_{ref:06d}.png"))
            selected = "*" if ref == row["selected_reference"] else ""
            axis.set_title(f"{selected}Ref {ref}, view {c['view_angle_deg']:.1f}°\n"
                           f"PnP error {c['rotation_error_deg'] if c['rotation_error_deg'] is not None else 'N/A'}")
        for axis in axes.flat:
            axis.set_axis_off()
        fig.suptitle(row["failure"])
        fig.tight_layout()
        fig.savefig(work / "outputs" / "failure_cases" / f"{row['domain']}_{row['frame']:06d}.png", dpi=130)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "ref-source", "l0", "l4", "a-l0", "a-l4"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--window", action="store_true")
    args = parser.parse_args()
    datasets = {"L0": args.l0, "L4": args.l4}
    baselines = {"L0": args.a_l0, "L4": args.a_l4}
    ids = range(280, 400) if args.window else range(601)
    tag = "window" if args.window else "full"
    out = args.work / "outputs"
    refs = {idx: direction(pose) for idx, pose in labels(args.ref_source).items()}
    reports, diag_rows, diag_high, diag_group, curves = [], [], [], [], {}
    for domain, dataset in datasets.items():
        truth = labels(dataset)
        baseline = tracker_poses(baselines[domain])
        baseline_errors = errors(baseline, truth, ids, aligned=True)
        reports.append({"domain": domain, "group": "A", "track": "frame_0_aligned", **stats(baseline_errors)})
        curves[domain] = {"A (frame 0 aligned)": baseline_errors}
        predictions = load(out / f"stage2_{domain}_{tag}.json")
        for group in GROUPS:
            rows = predictions[group]
            pose = {int(idx): np.array(row["pose"]) for idx, row in rows.items() if row["pose"] is not None}
            direct = errors(pose, truth, ids)
            curves[domain][group + " (direct)"] = direct
            for track, bundle in (("direct", direct), ("frame_0_aligned", errors(pose, truth, ids, aligned=True))):
                # Window-only predictions have no frame 0, so an aligned score is unavailable.
                reports.append({"domain": domain, "group": group, "track": track, **stats(bundle)})
            details = diagnose(rows, truth, refs, range(280, 400))
            critical = [row for row in details if 312 <= row["frame"] <= 342]
            diag_rows.extend({"domain": domain, "group": group, **row} for row in details)
            diag_high.extend({"domain": domain, "group": group, **row} for row in critical)
            diag_group.append({"domain": domain, "group": group, "window": diag_summary(details),
                               "critical_312_342": diag_summary(critical)})
    summary = "exp1_summary_window280_399" if args.window else "exp1_summary_full601"
    write(out / f"{summary}.json", reports)
    table(out / f"{summary}.csv", reports)
    if args.window:
        write(out / "diag_window280_399.json", {"groups": diag_group, "frames": diag_rows})
        table(out / "diag_window280_399.csv", diag_rows)
    write(out / "diag_312_342.json", {"groups": diag_group, "frames": diag_high})
    table(out / "diag_312_342.csv", diag_high)
    if not args.window:
        figures(args.work, datasets, curves, diag_rows)
        window_reports = [{**row} for row in reports if row["group"] == "A"]
        # Derive 120-frame aligned tracks from the full-sequence first-frame anchors.
        for row in window_reports:
            values = curves[row["domain"]]["A (frame 0 aligned)"]
            row.update(stats({idx: values[idx] for idx in range(280, 400)}))
        for domain, dataset in datasets.items():
            truth = labels(dataset)
            predictions = load(out / f"stage2_{domain}_full.json")
            for group in GROUPS:
                pose = {int(i): np.asarray(row["pose"]) for i, row in predictions[group].items()
                        if row["pose"] is not None}
                for track, aligned in (("direct", False), ("frame_0_aligned", True)):
                    window_reports.append({"domain": domain, "group": group, "track": track,
                                           **stats(errors(pose, truth, range(280, 400), aligned=aligned))})
        write(out / "exp1_summary_window280_399.json", window_reports)
        table(out / "exp1_summary_window280_399.csv", window_reports)


if __name__ == "__main__":
    main()
