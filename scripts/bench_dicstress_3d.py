"""Run 3D stereo dicstress Slice A / Slice B benchmarks and write CSV tables."""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion

from accuracy_dicstress_3d import evaluate_solver, load_disptruth_3d


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "dicstress" / "out"
EXE = REPO_ROOT / "dicstress" / "run_dicstress"
CASE = "tension_shear_stressmed_grad_stereo_noise"
TRUTH_DIR = OUT_DIR / "tension_shear_stressmed_stereo_disptruth"

LINE_RE = re.compile(
    r"^(?P<case>\S+)\s*\|\s*(?P<corr>\S+)\s*\|\s*(?P<seed>\S+)\s*\|\s*"
    r"valid=\s*(?P<valid>\d+)/(?P<total>\d+).*\|\s*(?P<ms>[\d.]+)\s*ms$"
)


def run_slice(
    flag: str,
    save_dir: Path,
    runs: int,
) -> dict[tuple[str, str], list[float]]:
    timings: dict[tuple[str, str], list[float]] = {}
    cmd = [str(EXE), flag, "--save-dir", str(save_dir)]
    for rr in range(runs):
        print(f"=== {flag} Run {rr + 1}/{runs} ===")
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            check=True,
            text=True,
            capture_output=True,
        )
        print(proc.stdout, end="")
        for line in proc.stdout.splitlines():
            m = LINE_RE.match(line.strip())
            if m:
                key = (m.group("corr"), m.group("seed"))
                timings.setdefault(key, []).append(float(m.group("ms")))
    return timings


def write_slice_csv(
    out_csv: Path,
    timings: dict[tuple[str, str], list[float]],
    save_dir: Path,
    u_gt: np.ndarray,
    v_gt: np.ndarray,
    w_gt: np.ndarray,
    interior: np.ndarray,
) -> None:
    rows: list[dict[str, object]] = []
    for (corr, seed), ms_list in timings.items():
        csv_path = save_dir / f"{CASE}_{corr}_{seed}" / "dic_results_frame1.csv"
        st = evaluate_solver(csv_path, u_gt, v_gt, w_gt, interior)
        rows.append(
            {
                "case": CASE,
                "corr_strategy": corr,
                "stereo_seed_strategy": seed,
                "median_ms": round(statistics.median(ms_list), 2),
                "min_ms": round(min(ms_list), 2),
                "max_ms": round(max(ms_list), 2),
                "valid": st["valid"],
                "interior": st["interior"],
                "rmse_u_mm": round(float(st["rmse_u"]), 6),
                "rmse_v_mm": round(float(st["rmse_v"]), 6),
                "rmse_w_mm": round(float(st["rmse_w"]), 6),
                "rmse_3d_mm": round(float(st["rmse_3d"]), 6),
                "med_err_mm": round(float(st["med_err"]), 6),
                "max_err_mm": round(float(st["max_err"]), 6),
            }
        )

    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 3D stereo dicstress Slice A / Slice B benchmarks"
    )
    parser.add_argument(
        "--slice",
        choices=("a", "b", "all"),
        default="all",
    )
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    if not EXE.exists():
        raise FileNotFoundError(
            f"Missing {EXE}. Run `python dicstress/compile_felix.py` first."
        )

    roi = (
        np.fromfile(OUT_DIR / "roi_mask_3d.bin", dtype=np.uint8).reshape(
            2056, 2464
        )
        > 0
    )
    interior = binary_erosion(roi, structure=np.ones((31, 31), dtype=bool))
    u_gt, v_gt, w_gt = load_disptruth_3d(TRUTH_DIR)

    if args.slice in ("a", "all"):
        save_a = OUT_DIR / "felix_dic_3d_slice_a"
        timings_a = run_slice("--stereo-slice-a", save_a, args.runs)
        write_slice_csv(
            OUT_DIR / "dicstress_3d_slice_a.csv",
            timings_a,
            save_a,
            u_gt,
            v_gt,
            w_gt,
            interior,
        )

    if args.slice in ("b", "all"):
        save_b = OUT_DIR / "felix_dic_3d_slice_b"
        timings_b = run_slice("--stereo-slice-b", save_b, args.runs)
        write_slice_csv(
            OUT_DIR / "dicstress_3d_slice_b.csv",
            timings_b,
            save_b,
            u_gt,
            v_gt,
            w_gt,
            interior,
        )


if __name__ == "__main__":
    main()
