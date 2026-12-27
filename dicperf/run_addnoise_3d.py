"""Add heteroscedastic (DIC Challenge 2.0) noise to dicperf 3D TIFFs."""

from __future__ import annotations

import argparse
from pathlib import Path

from run_addnoise_2d import process_dir


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add DIC Challenge 2.0 noise to dicperf 3D images"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma-min", type=float, default=1.0)
    parser.add_argument("--sigma-max", type=float, default=8.0)
    args = parser.parse_args()

    src_dirs = sorted(
        pp
        for pp in OUT_DIR.iterdir()
        if pp.is_dir() and pp.name.endswith("_3d")
    )
    if not src_dirs:
        raise FileNotFoundError(
            f"No *_3d image dirs in {OUT_DIR}. "
            "Run dicperf/run_riley_3d_speckle.py first."
        )

    for src_dir in src_dirs:
        process_dir(
            src_dir,
            seed=args.seed,
            sigma_min=args.sigma_min,
            sigma_max=args.sigma_max,
        )


if __name__ == "__main__":
    main()
