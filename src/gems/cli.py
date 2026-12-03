"""Command line: `gems run --config <toml>`, `gems validate <tif>` and `gems dem`."""

import argparse
import sys
from pathlib import Path

from gems.runner import DEFAULTS, InvalidSubmissionError, run_experiment
from gems.submission import validate_submission


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gems", description="GEMS Prize fault probability maps.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run an experiment from a TOML config.")
    run.add_argument("--config", required=True, help="Path to a TOML config, e.g. configs/v1.toml")

    val = sub.add_parser("validate", help="Check a GeoTIFF against the submission format.")
    val.add_argument("tif", help="GeoTIFF to check")
    val.add_argument("--features", default=DEFAULTS["data"]["features"], help="Reference grid raster")
    val.add_argument("--labels", default=DEFAULTS["data"]["labels"], help="Label raster defining the study area")

    dem = sub.add_parser("dem", help="Build terrain features from the 1 m DEM tiles (V4).")
    dem.add_argument("--items", default="data/tnm_items.json", help="JSON array of DEM tile URLs or paths")
    dem.add_argument("--out", default="data/dem-features.tif", help="Output raster on the submission grid")
    dem.add_argument("--grid", default=DEFAULTS["data"]["features"], help="Raster whose grid to match")
    dem.add_argument("--resolution", type=float, default=4.0, help="Metres to read each tile at")
    dem.add_argument("--cache", default="data/dem-cache", help="Folder of per-tile results, for resuming")
    dem.add_argument("--workers", type=int, default=6)
    dem.add_argument("--limit", type=int, default=None, help="Process only the first N tiles (for trials)")
    dem.add_argument("--skip", type=int, default=0, help="Skip the first N tiles (for trials)")

    args = parser.parse_args(argv)

    if args.command == "dem":
        from gems.dem import build_dem_features, read_sources
        from gems.raster import read_grid

        sources = read_sources(Path(args.items))[args.skip :]
        sources = sources[: args.limit] if args.limit else sources
        build_dem_features(
            sources, read_grid(Path(args.grid)), Path(args.out),
            resolution=args.resolution, cache=Path(args.cache), workers=args.workers,
        )
        return 0

    if args.command == "run":
        try:
            result = run_experiment(args.config)
        except InvalidSubmissionError as e:
            print(e, file=sys.stderr)
            return 1
        print(f"Submission: {result.submission_path}")
        return 0

    problems = validate_submission(args.tif, args.features, args.labels)
    if not problems:
        print(f"{args.tif}: valid submission.")
        return 0
    print(f"{args.tif}: {len(problems)} problem(s):")
    for p in problems:
        print(f"- {p}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
