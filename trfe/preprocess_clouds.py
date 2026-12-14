"""Sample aligned ModelNet40 and 100 NASA spacecraft into point-normal clouds.

ModelNet40 keeps the manually aligned orientation: +X is forward and +Y is up.
NASA clouds are centered and scaled in the file frame. Their body axes are not
labeled here, because that alignment is a semantic choice rather than a
bounding-box axis.
"""

from __future__ import annotations

import json
import logging
import re
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent
MODELNET = ROOT / "data" / "modelnet40_aligned"
NASA = ROOT / "data" / "NASA-3D-Resources" / "3D Models"
OUT = ROOT / "data" / "processed"
MODELNET_COUNT = 2048
NASA_COUNT = 4000
NASA_KEEP = 100
# Redundant capsules, concept studies, and near-duplicate buses removed so the
# 100-model set still contains Voyager, TESS, Swift, WMAP, and the other
# spacecraft that sort late alphabetically.
# Rockets, crew vehicles, stations, and one formation-flying concept. These do
# not have the satellite body frame used for fine-tuning.
REJECT_NAMES = {
    "Agena Target Vehicle",
    "Apollo Lunar Module",
    "Apollo Soyuz",
    "Ares 1",
    "Atlas 6 (Friendship 7)",
    "Atlas 7 (Aurora 7)",
    "Atlas 9 (Faith 7)",
    "Explorer Jupiter-C Rocket",
    "Gateway",
    "Gemini",
    "International Space Station (ISS)",
    "Laser Interferometer Space Antenna (LISA)",
    "Mir",
    "Redstone 3 (Freedom 7)",
    "Saturn V",
    "Skylab",
    "Solar Sail Concept",
    "Space Shuttle",
}
# Near-duplicates only. Real satellites that were previously removed to make
# room for the alphabetical cutoff are restored as replacements.
DROP_NAMES = {
    "Cluster II",
    "Tracking and Data Relay Satellites (TRDS)",
}

EXCLUDE = (
    "asteroid",
    "supernova",
    "astronaut",
    "spacesuit",
    "suit",
    "glove",
    "helmet",
    "wrench",
    "hammer",
    "grease",
    "ratchet",
    "building",
    "control room",
    "crawler",
    "gantry",
    "dish",
    "radome",
    "rover",
    "helicopter",
    "pistol",
    "habitat",
    "lock bag",
    "tauri",
    "cassiopeia",
    "ben franklin",
    "parts",
    "carriers",
    "infrared camera",
    "wide field planetary",
    "orbital replacement",
    "flight system support",
    "base station",
    "headquarters",
    "vehicle assembly",
    "mobile launcher",
    "x-57",
    "global hawk",
    "ingenuity",
    "rassor",
    "robonaut",
    "curiosity",
    "scarecrow",
    "viking lander",
    "insight",
    "crew escape",
    "crew lock",
    "super lightweight",
    "tether",
    "firefly",
    "argo",
    "grease gun",
    "deep space network",
    "extravehicular",
    "cosmic origins spectrograph",
    "satellite kit",
    "cassini assembly",
    "canadarm",
    "cubesat - 1 ru",
    "cubesat - 2 ru",
    "lunar laser communications",
    "sextant",
    "space exploration vehicle",
)


def as_mesh(loaded) -> trimesh.Trimesh:
    if isinstance(loaded, trimesh.Scene):
        parts = [geom for geom in loaded.geometry.values() if isinstance(geom, trimesh.Trimesh) and len(geom.faces)]
        if not parts:
            raise ValueError("scene has no faces")
        loaded = trimesh.util.concatenate(parts)
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError("mesh has no faces")
    return loaded


def sample_cloud(path: str, count: int) -> np.ndarray:
    loaded = trimesh.load(path, force="mesh", process=False)
    mesh = as_mesh(loaded)
    points, face_ids = trimesh.sample.sample_surface(mesh, count)
    normals = np.asarray(mesh.face_normals[face_ids], dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    center = points.mean(axis=0)
    points = points - center
    radius = float(np.linalg.norm(points, axis=1).max())
    if radius <= 1e-8:
        raise ValueError("sampled cloud has zero radius")
    points = points / radius
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.clip(lengths, 1e-8, None)
    cloud = np.concatenate([points, normals], axis=1)
    if not np.isfinite(cloud).all():
        raise ValueError("non-finite sample")
    return cloud.astype(np.float32)


def sample_job(job: tuple[str, int]) -> tuple[str, np.ndarray | None, str | None]:
    logging.getLogger("trimesh").setLevel(logging.ERROR)
    path, count = job
    try:
        return path, sample_cloud(path, count), None
    except Exception as exc:
        return path, None, f"{type(exc).__name__}: {exc}"


def write_class(split: str, category: str, rows: list[tuple[str, np.ndarray]]) -> None:
    rows.sort(key=lambda item: item[0])
    destination = OUT / "modelnet40" / split
    destination.mkdir(parents=True, exist_ok=True)
    names = np.array([Path(path).stem for path, _ in rows])
    clouds = np.stack([cloud for _, cloud in rows], axis=0)
    np.savez_compressed(destination / f"{category}.npz", points=clouds, names=names)


def process_modelnet(workers: int) -> dict:
    summary = {"classes": 0, "clouds": 0, "failed": []}
    classes = sorted(path.name for path in MODELNET.iterdir() if path.is_dir())
    for category in classes:
        for split in ("train", "test"):
            target = OUT / "modelnet40" / split / f"{category}.npz"
            if target.is_file():
                with np.load(target) as saved:
                    summary["clouds"] += int(saved["points"].shape[0])
                continue
            files = sorted((MODELNET / category / split).glob("*.off"))
            if not files:
                continue
            jobs = [(str(path), MODELNET_COUNT) for path in files]
            rows = []
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for path, cloud, error in pool.map(sample_job, jobs, chunksize=4):
                    if cloud is None:
                        summary["failed"].append({"file": path, "error": error})
                    else:
                        rows.append((path, cloud))
            if rows:
                write_class(split, category, rows)
                summary["clouds"] += len(rows)
        summary["classes"] += 1
        print(f"modelnet {category}: total clouds {summary['clouds']}, failed {len(summary['failed'])}", flush=True)
    return summary


def spacecraft_base(name: str) -> str:
    name = re.sub(r"\s*\([A-E]\)", "", name)
    name = re.sub(r"\s*\((High Res|IGOAL|Internal|Triana)\)", "", name)
    name = re.sub(r"\s*\(\d{4}\)", "", name)
    return re.sub(r"\s+", " ", name).strip()


def select_nasa(limit: int | None) -> list[dict]:
    grouped: dict[str, list[Path]] = {}
    for folder in sorted(path for path in NASA.iterdir() if path.is_dir()):
        lowered = folder.name.lower()
        if any(term in lowered for term in EXCLUDE):
            continue
        glbs = [path for path in folder.glob("*.glb") if path.is_file() and path.stat().st_size > 10_000]
        if not glbs:
            continue
        base = spacecraft_base(folder.name)
        if base in DROP_NAMES or base in REJECT_NAMES:
            continue
        grouped.setdefault(base, []).extend(glbs)
    chosen = []
    for base, glbs in sorted(grouped.items()):
        path = max(glbs, key=lambda item: item.stat().st_size)
        chosen.append({"name": base, "source": str(path), "bytes": path.stat().st_size})
    chosen.sort(key=lambda item: item["name"].lower())
    if limit is not None and len(chosen) != limit:
        raise RuntimeError(f"{len(chosen)} spacecraft meshes passed the filter; expected {limit}")
    assign_stable_ids(chosen)
    return chosen


def assign_stable_ids(chosen: list[dict]) -> None:
    """Keep ids already stored for a name, and give new models the freed ids."""
    manifest_path = OUT / "nasa100" / "manifest.json"
    pinned = {}
    if manifest_path.is_file():
        for item in json.loads(manifest_path.read_text(encoding="utf-8"))["models"]:
            pinned[item["name"]] = item["id"]
    used = set()
    fresh = []
    for item in chosen:
        previous = pinned.get(item["name"])
        if previous is not None and previous not in used:
            item["id"] = previous
            used.add(previous)
        else:
            fresh.append(item)
    free = [f"{index:03d}" for index in range(len(chosen)) if f"{index:03d}" not in used]
    fresh.sort(key=lambda item: item["name"].lower())
    if len(free) != len(fresh):
        raise RuntimeError(f"Cannot assign ids: {len(fresh)} new models and {len(free)} free ids")
    for item, identifier in zip(fresh, free):
        item["id"] = identifier
    chosen.sort(key=lambda item: item["id"])


def process_nasa(workers: int) -> dict:
    selected = select_nasa(NASA_KEEP)
    destination = OUT / "nasa100"
    destination.mkdir(parents=True, exist_ok=True)
    pending = []
    already = []
    for item in selected:
        expected_name = f"{item['id']}_{Path(item['source']).stem}.npz"
        existing = list(destination.glob(f"{item['id']}_*.npz"))
        if len(existing) == 1 and existing[0].name == expected_name:
            already.append(item)
        else:
            for path in existing:
                path.unlink()
            pending.append(item)
    written = [dict(item, points=NASA_COUNT, body_axes=None, axis_status="unlabeled") for item in already]
    failed = []
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(sample_job, (item["source"], NASA_COUNT)): item for item in pending}
            for index, future in enumerate(as_completed(futures), start=1):
                item = futures[future]
                _path, cloud, error = future.result()
                record = dict(item)
                record["points"] = NASA_COUNT
                record["body_axes"] = None
                record["axis_status"] = "unlabeled"
                if cloud is None:
                    record["error"] = error
                    failed.append(record)
                    print(f"nasa {index}/{len(pending)} {item['name']}: {error}", flush=True)
                else:
                    np.savez_compressed(destination / f"{item['id']}_{Path(item['source']).stem}.npz", points=cloud, name=item["name"])
                    written.append(record)
                    print(f"nasa {index}/{len(pending)} {item['name']}: ok", flush=True)
    written.sort(key=lambda item: item["id"])
    manifest = {
        "count": len(written),
        "normalization": "centroid removed, isotropic scale to unit radius, file orientation kept",
        "channels": ["x", "y", "z", "nx", "ny", "nz"],
        "body_axis_convention_required": {"x": "payload or telescope forward", "y": "solar-array axis", "z": "right hand"},
        "models": written,
        "failed": failed,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"written": len(written), "failed": len(failed), "candidates_before_limit": len(select_nasa(None))}


def main() -> None:
    logging.getLogger("trimesh").setLevel(logging.ERROR)
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-modelnet", action="store_true")
    parser.add_argument("--skip-nasa", action="store_true")
    args = parser.parse_args()
    report = {}
    try:
        if not args.skip_modelnet:
            report["modelnet40"] = process_modelnet(args.workers)
        if not args.skip_nasa:
            report["nasa100"] = process_nasa(args.workers)
    except Exception:
        traceback.print_exc()
        raise
    report_path = OUT / "preprocess_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
