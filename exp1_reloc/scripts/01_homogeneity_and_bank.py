"""Audit aligned inputs and freeze a 48-view metric reference bank."""

import argparse
import hashlib
import json
from pathlib import Path

import Imath
import numpy as np
import OpenEXR
from PIL import Image, ImageDraw


def load_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def labels(root):
    rows = map(json.loads, (root / "pose_labels.jsonl").read_text().splitlines())
    return {row["frame_index"]: row for row in rows}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_depth(path):
    exr = OpenEXR.InputFile(str(path))
    try:
        header = exr.header()
        window = header["dataWindow"]
        shape = (window.max.y - window.min.y + 1, window.max.x - window.min.x + 1)
        channel = "Depth.V" if "Depth.V" in header["channels"] else next(iter(header["channels"]))
        return np.frombuffer(exr.channel(channel, Imath.PixelType(Imath.PixelType.FLOAT)),
                             dtype=np.float32).reshape(shape)
    finally:
        exr.close()


def transform(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def project(points, intrinsics):
    pixels = points @ intrinsics.T
    return pixels[:, :2] / pixels[:, 2:]


def camera_directions(rows):
    centers = np.array([np.linalg.inv(row["target_to_camera_opencv"])[:3, 3] for row in rows])
    return centers / np.linalg.norm(centers, axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--l0-audit", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--ref-depth-dir", type=Path)
    args = parser.parse_args()
    bank = args.work / "ref_bank_48"
    out = args.work / "outputs"
    selection = load_json(out / "render_selection.json")
    manifests = [load_json(root / "render_manifest.json")
                 for root in (args.source, args.l0_audit, bank)]
    source, target, rendered = manifests
    checks = {key: source[key] == target[key] == rendered[key]
              for key in ("source_blend", "target_frame", "matrix_convention")}
    checks.update({key: source["camera"][key] == target["camera"][key] == rendered["camera"][key]
                   for key in ("resolution_px", "pixel_convention", "distortion")})
    intrinsics = np.array(source["camera"]["K"])
    checks["K"] = all(np.allclose(intrinsics, m["camera"]["K"], rtol=0, atol=1e-10)
                      for m in manifests)
    ref = labels(args.source)
    query = labels(args.l0_audit)
    aux = labels(bank)
    fly = [idx for idx, row in ref.items() if row["time_s"] >= 1800]
    ids = np.asarray(fly)[np.linspace(0, len(fly) - 1, 48, dtype=int)].tolist()
    checks["reference_ids"] = ids == selection["ids"] == list(aux)
    checks["render_poses"] = all(np.allclose(ref[idx]["target_to_camera_opencv"],
                                            aux[idx]["target_to_camera_opencv"],
                                            atol=1e-7, rtol=0) for idx in ids)
    checks["rgb_sha256"] = all(digest(args.source / name) == digest(bank / name) == value
                              for name, value in selection["rgb_sha256"].items())
    write_json(out / "homogeneity_audit.json", {"checks": checks, "K": intrinsics.tolist()})
    if not all(checks.values()):
        raise ValueError(f"Input audit failed: {checks}")
    ref_dirs = camera_directions([ref[idx] for idx in ids])
    query_dirs = camera_directions(list(query.values()))
    angles = np.degrees(np.arccos(np.clip(query_dirs @ ref_dirs.T, -1, 1)))
    nearest = angles.min(axis=1)
    write_json(out / "ref_indices_48.json", {
        "frames": [{key: ref[idx][key] for key in ("frame_index", "time_s", "range_m")} for idx in ids],
        "coverage": {"median_deg": float(np.median(nearest)), "p95_deg": float(np.percentile(nearest, 95)),
                     "max_deg": float(nearest.max()), "under_15_fraction": float(np.mean(nearest < 15))}})
    maps = bank / "points"
    masks = bank / "mask_png"
    samples = out / "reproj_samples"
    for directory in (maps, masks, samples):
        directory.mkdir(exist_ok=True)
    errors, overlays = {}, {}
    depth_root = args.ref_depth_dir or bank / "depth_exr"
    for idx in ids:
        pose = np.array(ref[idx]["target_to_camera_opencv"])
        depth = read_depth(depth_root / Path(aux[idx]["depth"]).name)
        mask = np.asarray(Image.open(bank / aux[idx]["mask"]).convert("RGBA"))[:, :, 3] >= 128
        Image.fromarray(mask.astype(np.uint8) * 255).save(masks / f"mask_{idx:06d}.png")
        y, x = np.nonzero(mask & np.isfinite(depth) & (depth > 0) & (depth < 5000))
        pixels = np.column_stack((x, y))
        rays = np.column_stack((pixels, np.ones(len(x)))) @ np.linalg.inv(intrinsics).T
        points = transform(rays * depth[y, x, None], np.linalg.inv(pose)).astype(np.float32)
        np.savez_compressed(maps / f"frame_{idx:06d}.npz", pixels=pixels.astype(np.uint16), points=points)
        projected = project(transform(points, pose), intrinsics)
        errors[idx] = {"points": len(points), "max_px": float(np.linalg.norm(projected - pixels, axis=1).max())}
        if idx in (ids[0], ids[len(ids) // 2], ids[-1]):
            draw_overlay(bank / ref[idx]["image"], projected, samples / f"source_{idx:06d}.png")
    for idx in (0, 280, 321, 399, 600):
        nearest_id = ids[int(np.argmax(query_dirs[idx] @ ref_dirs.T))]
        with np.load(maps / f"frame_{nearest_id:06d}.npz") as mapping:
            camera_points = transform(mapping["points"], np.array(query[idx]["target_to_camera_opencv"]))
        img = args.l0_audit / query[idx]["image"]
        mask = np.asarray(Image.open(args.l0_audit / "mask_png" / f"mask_{idx:06d}.png")) > 0
        pixels = project(camera_points[camera_points[:, 2] > 0], intrinsics)
        uv = np.rint(pixels).astype(int)
        on_canvas = ((uv[:, 0] >= 0) & (uv[:, 0] < mask.shape[1]) &
                     (uv[:, 1] >= 0) & (uv[:, 1] < mask.shape[0]))
        visible = uv[on_canvas]
        overlays[idx] = {"reference_id": nearest_id, "in_mask_fraction":
                         float(mask[visible[:, 1], visible[:, 0]].mean())}
        draw_overlay(img, pixels[on_canvas], samples / f"l0_{idx:06d}.png")
    maximum = max(row["max_px"] for row in errors.values())
    write_json(out / "reprojection_check.json", {"source_max_px": maximum, "source": errors,
                                                  "l0_offline_gt_alignment": overlays,
                                                  "passed": maximum < 0.5})
    if maximum >= 0.5:
        raise ValueError(f"Source reprojection failed: {maximum} px")
    write_json(bank / "bank_manifest.json", {"pose_source": "calibrated_upper_bound", "K": intrinsics.tolist(),
                                             "reference_ids": ids, "rgb_sha256": selection["rgb_sha256"]})


def draw_overlay(path, points, output):
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for x, y in points[::max(1, len(points) // 1000)]:
        draw.point((float(x), float(y)), fill=(20, 255, 120))
    image.save(output)


if __name__ == "__main__":
    main()
