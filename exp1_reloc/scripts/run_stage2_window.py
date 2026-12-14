"""Compute B, C1 and C2 over a contiguous interval without query labels."""

import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np

reloc = importlib.import_module("03_run_reloc")
MODES = {"B": ("raw", False), "C_end2end": ("normalized", True),
         "C_fixed_B_top5": ("raw", True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "query", "ref-features", "query-features", "bundlesdf", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--query-depth-dir", type=Path)
    parser.add_argument("--ref-point-dir", type=Path)
    parser.add_argument("--depth-step", type=float, default=0.005)
    parser.add_argument("--first", type=int, default=280)
    parser.add_argument("--last", type=int, default=399)
    parser.add_argument("--seed-results", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.bank / "bank_manifest.json").read_text())
    intrinsics = np.array(manifest["K"])
    rankings = {}
    for mode in ("raw", "normalized"):
        ref_ids, ref_vectors = reloc.features(args.ref_features, mode)
        query_ids, query_vectors = reloc.features(args.query_features, mode)
        if list(ref_ids) != manifest["reference_ids"]:
            raise ValueError("Frozen bank order differs from descriptors")
        rankings[mode] = {
            int(frame): ref_ids[np.argsort(-scores, kind="stable")[:5]]
            for frame, scores in zip(query_ids, query_vectors @ ref_vectors.T, strict=True)
        }

    reference = {False: {}, True: {}}
    for ref in ref_ids:
        path = (args.ref_point_dir or args.bank / "points") / f"frame_{ref:06d}.npz"
        with np.load(path) as mapping:
            points, pixels = mapping["points"], mapping["pixels"]
        for normalize in reference:
            reference[normalize][ref] = (points, reloc.roi(args.bank, ref, normalize), pixels)

    reloc.cv2.setNumThreads(1)
    reloc.torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(args.bundlesdf))
    matcher = importlib.import_module("loftr_wrapper").LoftrRunner()
    depth_dir = args.query_depth_dir or args.query / "depth_png_5mm"
    seed = json.loads(args.seed_results.read_text()) if args.seed_results else {}
    result = {group: seed.get(group, {}) for group in MODES}
    for frame in range(args.first, args.last + 1):
        for group, (mode, normalize) in MODES.items():
            idx = str(frame)
            if idx not in result[group]:
                result[group][idx] = reloc.solve(
                    frame, args.query, depth_dir, args.depth_step, intrinsics,
                    rankings[mode][frame], reference[normalize], matcher, seed=42,
                    normalize=normalize, record_spatial=280 <= frame <= 399)
        if (frame - args.first) % 20 == 0:
            print(f"Finished frame {frame}", flush=True)
    partial = args.output.with_suffix(".partial")
    partial.write_text(json.dumps(result, allow_nan=False))
    partial.replace(args.output)


if __name__ == "__main__":
    main()
