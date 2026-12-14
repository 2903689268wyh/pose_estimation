"""Run the existing Blender auxiliary renderer for only the frozen view IDs."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def main():
    renderer_path, output_path = map(Path, sys.argv[sys.argv.index("--") + 1:][:2])
    del sys.argv[sys.argv.index("--") + 1:sys.argv.index("--") + 3]
    spec = importlib.util.spec_from_file_location("aux_renderer", renderer_path)
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    args = renderer.arguments()
    rows = [json.loads(line) for line in
            (args.rgb_source_dir / "pose_labels.jsonl").read_text().splitlines()]
    fly = [row for row in rows if row["time_s"] >= 1800]
    selected = [fly[i * (len(fly) - 1) // 47] for i in range(48)]
    ids = [row["frame_index"] for row in selected]
    if len(set(ids)) != 48 or (ids[0], ids[-1]) != (args.frame_start, args.frame_end):
        raise ValueError("Unexpected reference view IDs")
    hashes = {}
    for row in selected:
        name = row["image"]
        with (args.rgb_source_dir / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    output_path.write_text(json.dumps({"ids": ids, "rgb_sha256": hashes}, indent=2))
    renderer.range = lambda *bounds: ids if bounds == (ids[0], ids[-1] + 1) else range(*bounds)
    source_manifest = json.loads((args.rgb_source_dir / "render_manifest.json").read_text())
    camera = source_manifest["camera"]
    config = json.loads(args.config.read_text())
    config["camera"].update(resolution_px=camera["resolution_px"][0],
                            full_fov_deg=camera["full_fov_deg"])
    config["target_motion"] = source_manifest["target_motion"]
    config["cases"][args.case]["trajectory_csv"] = source_manifest["trajectory_csv"]
    args.config = output_path.with_name("render_config_resolved.json")
    args.config.write_text(json.dumps(config, indent=2))
    renderer.arguments = lambda: args
    renderer.main()
    for name, expected in hashes.items():
        for root in (args.rgb_source_dir, args.output_dir):
            with (root / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"RGB SHA-256 mismatch: {root / name}")


if __name__ == "__main__":
    main()
