"""Run 3D plasticity plate-with-a-hole FE cases via rabbit-fem."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rabbit
import riley


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"
CASES = {
    "tension": HERE / "platehole3d_plas_tension.i",
    "tension_shear": HERE / "platehole3d_plas_tension_shear.i",
}


def summarize_exodus(name: str, exodus_path: Path) -> None:
    sim = riley.load_exodus(
        exodus_path,
        disp_keys=("disp_x", "disp_y", "disp_z"),
    )
    assert sim.disp is not None
    ux = sim.disp[0][:, -1]
    uy = sim.disp[1][:, -1]
    uz = sim.disp[2][:, -1]
    print(
        f"[3d {name}] nodes={sim.coords.shape[0]}, "
        f"frames={sim.disp[0].shape[1]}, "
        f"max|ux|={np.max(np.abs(ux)):.3f} mm, "
        f"max|uy|={np.max(np.abs(uy)):.3f} mm, "
        f"max|uz|={np.max(np.abs(uz)):.3f} mm"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run dicstress 3D plasticity FE simulations"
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
    msh_path = OUT_DIR / "mesh3d_holeplate.msh"
    if not msh_path.exists():
        print("[gmsh] Generating 3D HEX20 plate-with-a-hole mesh...")
        rabbit.run_gmsh(
            HERE / "mesh3d_holeplate.geo",
            out_msh_path=msh_path,
            dims=rabbit.EDims.THREED,
            order=2,
        )

    for name in args.cases:
        inp = CASES[name]
        print(
            f"[rabbit-fem] Solving 3D {name} ({inp.name}) on "
            f"{args.threads} threads..."
        )
        rabbit.run_rabbit(
            inp,
            extra_args=[f"--n-threads={args.threads}"],
            cwd=HERE,
        )
        exodus_path = OUT_DIR / f"platehole3d_plas_{name}.e"
        summarize_exodus(name, exodus_path)


if __name__ == "__main__":
    main()
