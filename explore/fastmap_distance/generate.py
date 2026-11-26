"""Generate configurations and intermediate matrices for distance exploration."""

import argparse
import json
from pathlib import Path

from .dataset import estimate_storage, generate_dataset
from runs import config_path


HERE = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path, default=config_path("distance_dataset.json"))
    parser.add_argument("--output", "-o", type=Path, default=HERE / "data" / "grid_10_points_1000")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, help="generate at most this many new configurations for a pilot")
    parser.add_argument("--dry-run", action="store_true", help="validate settings and estimate storage")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.dry_run:
        print(json.dumps(estimate_storage(config), indent=2))
        return 0
    manifest = generate_dataset(config, args.output, resume=args.resume, limit=args.limit)
    print(f"{manifest['status']}: {len(manifest['records'])} configurations in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
