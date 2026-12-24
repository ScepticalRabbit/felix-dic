"""Add heteroscedastic (DIC Challenge 2.0 Fig. 2) noise to dicstress TIFFs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"


def add_heteroscedastic_noise(
    img: np.ndarray,
    rng: np.random.Generator,
    sigma_min: float,
    sigma_max: float,
) -> np.ndarray:
    """Add grey-level-dependent Gaussian noise linear from sigma_min to max."""
    arr = img.astype(np.float64)
    sigma = sigma_min + (sigma_max - sigma_min) * (arr / 255.0)
    noisy = arr + rng.normal(loc=0.0, scale=sigma)
    return np.clip(np.rint(noisy), 0.0, 255.0).astype(np.uint8)


def process_dir(
    src_dir: Path,
    *,
    seed: int,
    sigma_min: float,
    sigma_max: float,
) -> None:
    dst_dir = src_dir.parent / f"{src_dir.name}_noise"
    dst_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    tiffs = sorted(src_dir.glob("*.tiff"))
    for src_path in tiffs:
        with Image.open(src_path) as im:
            arr = np.asarray(im)
        noisy = add_heteroscedastic_noise(arr, rng, sigma_min, sigma_max)
        dst_name = src_path.name.replace(src_dir.name, dst_dir.name, 1)
        dst_path = dst_dir / dst_name
        Image.fromarray(noisy).save(dst_path)

    print(
        f"[noise] {src_dir.name} -> {dst_dir.name} "
        f"({len(tiffs)} images, sigma={sigma_min:.1f}..{sigma_max:.1f} GL)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add DIC Challenge 2.0 heteroscedastic noise to dicstress"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma-min", type=float, default=1.0)
    parser.add_argument("--sigma-max", type=float, default=8.0)
    args = parser.parse_args()

    src_dirs = sorted(
        pp
        for pp in OUT_DIR.iterdir()
        if pp.is_dir() and not pp.name.endswith("_noise")
    )
    if not src_dirs:
        raise FileNotFoundError(
            f"No source image directories found in {OUT_DIR}. "
            "Run dicstress/run_riley.py first."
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
