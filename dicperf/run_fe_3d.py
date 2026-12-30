"""Run 3D plasticity plate-with-a-hole FE case via rabbit-fem."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rabbit
import riley


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"
INP_PATH = HERE / "platehole3d_plas_tension.i"


def summarize_exodus(exodus_path: Path) -> None:
    sim = riley.load_exodus(
        exodus_path,
        disp_keys=("disp_x", "disp_y", "disp_z"),
    )
    assert sim.disp is not None
    ux = sim.disp[0][:, -1]
    uy = sim.disp[1][:, -1]
    uz = sim.disp[2][:, -1]
    print(
        f"[3d tension] nodes={sim.coords.shape[0]}, "
        f"frames={sim.disp[0].shape[1]}, "
        f"max|ux|={np.max(np.abs(ux)):.3f} mm, "
        f"max|uy|={np.max(np.abs(uy)):.3f} mm, "
        f"max|uz|={np.max(np.abs(uz)):.3f} mm"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run dicperf 3D plasticity FE simulation (64 frames)"
    )
    parser.add_argument("--threads", type=int, default=8)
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

    print(
        f"[rabbit-fem] Solving 3D tension ({INP_PATH.name}) on "
        f"{args.threads} threads..."
    )
    rabbit.run_rabbit(
        INP_PATH,
        extra_args=[f"--n-threads={args.threads}"],
        cwd=HERE,
    )
    summarize_exodus(OUT_DIR / "platehole3d_plas_tension.e")


if __name__ == "__main__":
    main()
