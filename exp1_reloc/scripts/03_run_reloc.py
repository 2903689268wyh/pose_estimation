"""Group B single-frame relocation and deterministic L0 shuffle test."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True

import cv2
import numpy as np
from PIL import Image
import torch

from roi import from_roi, masked_roi

SIZE = 384


def roi(root, idx, normalize=False):
    with Image.open(root / "frames" / f"frame_{idx:06d}.png") as img:
        rgb = np.asarray(img.convert("RGB"))
    with Image.open(root / "mask_png" / f"mask_{idx:06d}.png") as img:
        mask = np.asarray(img.convert("L")) > 0
    crop, origin, side = masked_roi(rgb, mask, SIZE, normalize=normalize)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return gray[..., None], origin, side, mask


def read_query_depth(directory, idx, step):
    path = directory / f"depth_{idx:06d}.png"
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError(f"Expected uint16 axial-depth PNG: {path}")
    return depth.astype(np.float32) * step


def pixel_lookup(points, shape, pixels):
    rounded = np.rint(points).astype(int)
    x, y = rounded.T
    valid = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
    lookup = np.full(shape, -1, dtype=np.int32)
    lookup[pixels[:, 1], pixels[:, 0]] = np.arange(len(pixels))
    indices = np.full(len(points), -1, dtype=np.int32)
    indices[valid] = lookup[y[valid], x[valid]]
    return indices


def silhouette_iou(points, rvec, tvec, intrinsics, mask):
    positive = (points @ cv2.Rodrigues(rvec)[0][2] + tvec[2, 0]) > 0
    if not np.any(positive):
        return 0.0
    projected, _ = cv2.projectPoints(points[positive], rvec, tvec, intrinsics, None)
    x, y = np.rint(projected.reshape(-1, 2)).astype(int).T
    valid = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    silhouette = np.zeros(mask.shape, dtype=np.uint8)
    silhouette[y[valid], x[valid]] = 1
    silhouette = cv2.morphologyEx(silhouette, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    return float(np.count_nonzero(silhouette & mask) / np.count_nonzero(silhouette | mask))


def candidate(matches, reference, query, depth, intrinsics, seed, record_spatial=False):
    points, ref_roi, pixels = reference
    _, origin, side, _ = ref_roi
    _, query_origin, query_side, mask = query
    ref_uv = from_roi(matches[:, :2], origin, side, SIZE)
    query_uv = from_roi(matches[:, 2:4], query_origin, query_side, SIZE)
    ids = pixel_lookup(ref_uv, mask.shape, pixels)
    usable = ids >= 0
    xyz = points[ids[usable]]
    uv = query_uv[usable]
    metrics = {"matches": len(matches), "valid_2d3d": len(xyz)}
    if len(xyz) < 12:
        return None, metrics
    cv2.setRNGSeed(seed)
    solved, rvec, tvec, inliers = cv2.solvePnPRansac(
        xyz, uv, intrinsics, None, iterationsCount=2000, reprojectionError=3.0,
        confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    count = 0 if inliers is None else len(inliers)
    metrics["ransac_inliers"] = count
    if not solved or count < 12:
        return None, metrics
    take = inliers.ravel()
    if record_spatial:
        roi_uv = matches[usable][take, 2:4]
        cells = np.clip(np.floor(4 * roi_uv / SIZE).astype(int), 0, 3)
        metrics["ransac_query_grid_4x4"] = np.bincount(
            4 * cells[:, 1] + cells[:, 0], minlength=16).reshape(4, 4).tolist()
    solved, rvec, tvec = cv2.solvePnP(
        xyz[take], uv[take], intrinsics, None, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not solved:
        return None, metrics
    rotation = cv2.Rodrigues(rvec)[0]
    z = xyz[take] @ rotation[2] + tvec[2, 0]
    x, y = np.rint(uv[take]).astype(int).T
    in_image = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
    observed = np.zeros_like(z)
    observed[in_image] = depth[y[in_image], x[in_image]] * mask[y[in_image], x[in_image]]
    valid = (observed > 0) & (z > 0)
    metrics["positive_depth_fraction"] = float(np.mean(z > 0))
    metrics["depth_pairs"] = int(valid.sum())
    if valid.sum() < 12:
        return None, metrics
    residual = np.abs(z[valid] - observed[valid])
    iou = silhouette_iou(points, rvec, tvec, intrinsics, mask)
    rate = float(np.count_nonzero(residual <= 0.5) / count)
    median = float(np.median(residual))
    metrics.update({"depth_inlier_rate": rate, "median_depth_residual_m": median, "mask_iou": iou})
    if rate < 0.35 or median > 0.75 or iou < 0.15 or metrics["positive_depth_fraction"] < 0.95:
        return None, metrics
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, tvec[:, 0]
    return pose.tolist(), metrics


def solve(idx, query_root, query_depth_dir, depth_step, intrinsics, ranked, references, matcher, seed,
          normalize=False, record_spatial=False):
    query = roi(query_root, idx, normalize)
    depth = read_query_depth(query_depth_dir, idx, depth_step)
    match_groups = matcher.predict(np.stack([references[ref][1][0] for ref in ranked]),
                                   np.stack([query[0]] * len(ranked)))
    results = []
    for ref, matches in zip(ranked, match_groups, strict=True):
        pose, metrics = candidate(matches, references[ref], query, depth, intrinsics, seed, record_spatial)
        results.append({"reference_id": int(ref), "pose": pose, **metrics})
    valid = [row for row in results if row["pose"] is not None]
    selected = max(valid, key=lambda row: (row["depth_inlier_rate"], row["mask_iou"],
                                           -row["median_depth_residual_m"], row["ransac_inliers"]),
                   default=None)
    return {"status": "SOLVED" if selected else "UNSOLVED",
            "pose": selected["pose"] if selected else None,
            "selected_reference": selected["reference_id"] if selected else None,
            "candidates": results}


def features(prefix, mode="raw"):
    ids = np.load(prefix.with_name(prefix.name + "_ids.npy"))
    vectors = np.load(prefix.with_name(prefix.name + f"_{mode}.npy"))
    return ids, vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "query", "ref-features", "query-features", "bundlesdf", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--ref-point-dir", type=Path,
                        help="Frozen point maps from the bank builder’s --ref-depth-dir source")
    parser.add_argument("--query-depth-dir", type=Path)
    parser.add_argument("--depth-step", type=float, default=0.005)
    args = parser.parse_args()
    manifest = json.loads((args.bank / "bank_manifest.json").read_text())
    intrinsics = np.array(manifest["K"])
    ref_ids, ref_vectors = features(args.ref_features)
    query_ids, query_vectors = features(args.query_features)
    if list(ref_ids) != manifest["reference_ids"]:
        raise ValueError("Reference descriptors do not match frozen bank IDs")
    order = list(range(280, 400))
    similarities = query_vectors @ ref_vectors.T
    rankings = {int(idx): ref_ids[np.argsort(-scores, kind="stable")[:5]]
                for idx, scores in zip(query_ids, similarities, strict=True)}
    references = {}
    for idx in ref_ids:
        path = (args.ref_point_dir or args.bank / "points") / f"frame_{idx:06d}.npz"
        with np.load(path) as mapping:
            references[idx] = (mapping["points"], roi(args.bank, idx), mapping["pixels"])
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(args.bundlesdf))
    matcher = importlib.import_module("loftr_wrapper").LoftrRunner()
    depth_dir = args.query_depth_dir or args.query / "depth_png_5mm"

    def run(indices):
        return {frame: solve(frame, args.query, depth_dir, args.depth_step, intrinsics,
                             rankings[frame], references, matcher, 42)
                for frame in indices}

    sequential = run(order)
    shuffled = run(np.random.default_rng(42).permutation(order).tolist())
    mismatches = [idx for idx in order if sequential[idx]["status"] != shuffled[idx]["status"]]
    deltas = [float(np.max(np.abs(np.asarray(sequential[idx]["pose"]) - shuffled[idx]["pose"])))
              for idx in order if sequential[idx]["pose"] is not None and shuffled[idx]["pose"] is not None]
    maximum = max(deltas, default=None)
    passed = maximum is not None and maximum < 1e-6 and not mismatches
    report = {"seed": 42, "frames": len(order), "jointly_solved": len(deltas),
              "unsolved_count": sum(row["pose"] is None for row in sequential.values()),
              "status_mismatches": mismatches, "max_abs_pose_delta": maximum, "passed": passed}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    args.output.with_name("B_L0_280_399.json").write_text(
        json.dumps(sequential, indent=2, allow_nan=False) + "\n")
    if not passed:
        raise ValueError(f"Shuffle gate failed: {report}")


if __name__ == "__main__":
    main()
