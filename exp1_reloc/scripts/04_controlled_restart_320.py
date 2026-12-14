"""Run fresh BundleSDF short sequences with no labels in tracker inputs."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import yaml

ev = __import__("05_eval_exp1")


def scale_from_header(path):
    # In both baseline formats the scalar is on line two, before any frame records.
    with path.open() as stream:
        stream.readline()
        line = stream.readline().strip().rstrip(",")
    key, value = line.split(":", 1)
    if json.loads(key) != "meters_per_unit":
        raise ValueError(f"Missing scale header: {path}")
    return float(value)


def prepare(baseline, run, start, stop):
    video, track = run / "video", run / "track"
    scale = scale_from_header(baseline / "video" / "scale.json")
    for name in ("rgb", "depth", "masks"):
        (video / name).mkdir(parents=True, exist_ok=True)
        for idx in range(start, stop + 1):
            file = Path(name) / f"{idx:06d}.png"
            shutil.copyfile(baseline / "video" / file, video / file)
    shutil.copyfile(baseline / "video" / "cam_K.txt", video / "cam_K.txt")
    ev.write(video / "scale.json", {"meters_per_unit": scale, "frame_ids": list(range(start, stop + 1)),
                                    "depth_encoding": "uint16 millimeters in tracker units"})
    track.mkdir(exist_ok=True)
    track_config = yaml.safe_load((baseline / "track" / "config_bundletrack.yml").read_text())
    track_config.update(data_dir=str(video), debug_dir=str(track) + "/",
                        init_pose_dir="", model_dir="")
    nerf = yaml.safe_load((baseline / "track" / "config_nerf.yml").read_text())
    nerf_dir = str(track / "nerf_with_bundletrack_online")
    nerf.update(datadir=nerf_dir, save_dir=nerf_dir)
    for name, config in (("config_bundletrack.yml", track_config), ("config_nerf.yml", nerf)):
        (track / name).write_text(yaml.safe_dump(config))
    return video, track


def run_tracking(args, domain, start, stop, baseline):
    run = args.work / "runs" / "restart_320" / domain / f"anchor_{start:06d}"
    cached = run / "tracking_complete.json"
    if not cached.is_file():
        video, track = prepare(baseline, run, start, stop)
        sys.path.insert(0, str(args.project))
        from smooth220_repro.run_smooth220 import run_bundlesdf
        previous = Path.cwd()
        os.chdir(run)
        try:
            run_bundlesdf({"bundlesdf_root": str(args.bundlesdf),
                           "start_nerf_keyframes": 5, "use_gui": False}, video, track)
        finally:
            os.chdir(previous)
        poses = ev.tracker_poses(run)
        if set(poses) != set(range(start, stop + 1)):
            raise RuntimeError(f"Short tracking outputs incomplete in {run}")
        ev.write(cached, {"start": start, "stop": stop})
    elif ev.load(cached) != {"start": start, "stop": stop}:
        raise ValueError(f"Existing restart range differs: {run}")
    return ev.tracker_poses(run)


def anchored(prediction, start, poses):
    anchor = np.array(prediction[str(start)]["pose"])
    inverse_first = np.linalg.inv(poses[start])
    estimates = {idx: pose @ inverse_first @ anchor for idx, pose in poses.items()}
    if not np.allclose(estimates[start], anchor, atol=1e-10, rtol=0):
        raise ValueError("Restart composition did not reproduce the anchor")
    return estimates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "project", "bundlesdf", "l0", "l4", "a-l0", "a-l4"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--domain", choices=("L0", "L4"), required=True)
    args = parser.parse_args()
    # Linux AF_UNIX limits socket paths to 107 bytes. Multiprocessing adds
    # temporary path components for its Manager; keep only IPC paths short.
    if len(os.fsencode(tempfile.gettempdir())) > 70:
        os.environ["TMPDIR"] = "/tmp"
        tempfile.tempdir = "/tmp"
    domain = args.domain
    baseline = args.a_l0 if domain == "L0" else args.a_l4
    dataset = args.l0 if domain == "L0" else args.l4
    out = args.work / "outputs"
    predictions = ev.load(out / f"stage2_{domain}_full.json")
    groups = {}
    for group, rows in predictions.items():
        start = next((idx for idx in range(321, 601) if rows[str(idx)]["pose"] is not None), None)
        if start is None:
            groups[group] = {"status": "no_solved_restart_anchor"}
            continue
        stop = max(350, start + 24)
        if stop > 600:
            groups[group] = {"status": "insufficient_frames", "anchor_frame": start}
            continue
        poses = run_tracking(args, domain, start, stop, baseline)
        estimates = anchored(rows, start, poses)
        groups[group] = {"status": "tracked", "anchor_frame": start, "last_frame": stop,
                         "delay_frames": start - 321, "estimates": {
                             idx: pose.tolist() for idx, pose in estimates.items()}}
    # Only after every tracker input and restart pose has been finalized, evaluate with GT.
    truth = ev.labels(dataset)
    baseline_poses = ev.tracker_poses(baseline)
    for record in groups.values():
        if record["status"] != "tracked":
            continue
        start = record["anchor_frame"]
        comparable = range(start, start + 21)
        estimates = {int(frame): np.array(pose) for frame, pose in record["estimates"].items()}
        restarted = ev.errors(estimates, truth, comparable)
        continuous = ev.errors(baseline_poses, truth, comparable, aligned=True)
        record["comparison"] = [
            {"frame": idx, "restart_rotation_deg": restarted[idx][0], "restart_translation_cm": restarted[idx][1],
             "A_rotation_deg": continuous[idx][0], "A_translation_cm": continuous[idx][1]} for idx in comparable]
        record["restart_stats"] = ev.stats(restarted)
        record["A_stats"] = ev.stats(continuous)
    ev.write(out / f"restart_320_{domain}.json", groups)


if __name__ == "__main__":
    main()
