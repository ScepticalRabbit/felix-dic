"""Run 2D plane-stress plasticity plate-with-a-hole FE cases via rabbit-fem."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rabbit
import riley


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"
CASES = {
    "tension": HERE / "platehole2d_plas_tension.i",
    "tension_shear": HERE / "platehole2d_plas_tension_shear.i",
}


def summarize_exodus(name: str, exodus_path: Path) -> None:
    sim = riley.load_exodus(
        exodus_path,
        disp_keys=("disp_x", "disp_y"),
    )
    assert sim.disp is not None
    ux = sim.disp[0][:, -1]
    uy = sim.disp[1][:, -1]
    coords = sim.coords
    # Estimate global rigid/shear rotation angle from top vs bottom midpoint.
    y_min = float(np.min(coords[:, 1]))
    y_max = float(np.max(coords[:, 1]))
    top_mask = coords[:, 1] > (y_max - 1e-3)
    mean_ux_top = float(np.mean(ux[top_mask]))
    mean_uy_top = float(np.mean(uy[top_mask]))
    rot_deg = float(np.rad2deg(np.arctan2(mean_ux_top, y_max - y_min)))
    print(
        f"[{name}] nodes={coords.shape[0]}, frames={sim.disp[0].shape[1]}, "
        f"max|ux|={np.max(np.abs(ux)):.3f} mm, "
        f"max|uy|={np.max(np.abs(uy)):.3f} mm, "
        f"top_uy={mean_uy_top:.3f} mm, shear_angle={rot_deg:.2f} deg"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run dicstress 2D plasticity FE simulations"
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=list(CASES.keys()),
        default=list(CASES.keys()),
    )
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    msh_path = OUT_DIR / "mesh2d_holeplate.msh"
    if not msh_path.exists():
        print("[gmsh] Generating 2D QUAD8 plate-with-a-hole mesh...")
        rabbit.run_gmsh(
            HERE / "mesh2d_holeplate.geo",
            out_msh_path=msh_path,
            dims=rabbit.EDims.TWOD,
            order=2,
        )

    for name in args.cases:
        inp = CASES[name]
        print(f"[rabbit-fem] Solving {name} ({inp.name}) on {args.threads} "
              f"threads...")
        rabbit.run_rabbit(
            inp,
            extra_args=[f"--n-threads={args.threads}"],
            cwd=HERE,
        )
        exodus_path = OUT_DIR / f"platehole2d_plas_{name}.e"
        summarize_exodus(name, exodus_path)


if __name__ == "__main__":
    main()
