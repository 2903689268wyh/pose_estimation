"""Report whether a render directory satisfies the smooth220 experiment contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import DatasetError, check_dataset, load_experiment_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_config = Path(__file__).resolve().parent / "configs" / "smooth220.yaml"
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--dataset", type=Path, help="Override dataset_root")
    args = parser.parse_args(argv)
    config = load_experiment_config(args.config)
    root = args.dataset or Path(config["dataset_root"])
    try:
        report = check_dataset(
            Path(root),
            int(config.get("frame_start", 0)),
            config.get("frame_end"),
            int(config.get("stride", 1)),
        )
    except DatasetError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
