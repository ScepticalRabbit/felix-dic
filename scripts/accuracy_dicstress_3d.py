"""Compute 3D stereo DIC accuracy (u, v, w in mm) vs Riley world-space ground truth."""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "dicstress" / "out"
SUBSET_SIZE = 31

CASES = (
    (
        "tension_stressmed_grad_stereo_noise",
        "tension_stressmed_stereo_disptruth",
    ),
    (
        "tension_shear_stressmed_grad_stereo_noise",
        "tension_shear_stressmed_stereo_disptruth",
    ),
)

FELIX_SOLVERS = (
    "raster",
    "raster_simd",
    "raster_repair",
    "rast_rel_simd",
    "reliability",
    "reliability_simd",
)


def load_disptruth_3d(
    truth_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prefix = truth_dir.name
    fields = []
    for ff in range(3):
        p = truth_dir / f"{prefix}_cam0_frame0_field{ff}.csv"
        fields.append(np.loadtxt(p, delimiter=",", dtype=np.float64))
    return fields[0], fields[1], fields[2]


def load_stereo_csv(
    csv_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with csv_path.open("r", encoding="utf-8") as fh:
        header = [
            col.strip().strip('"')
            for col in fh.readline().strip().split(",")
            if col.strip()
        ]
    col_idx = {name: ii for ii, name in enumerate(header)}
    sx_col = col_idx["subset_x"]
    sy_col = col_idx["subset_y"]
    if "u_mm" in col_idx:
        u_col, v_col, w_col = col_idx["u_mm"], col_idx["v_mm"], col_idx["w_mm"]
    elif "stereo_disp_u_mm" in col_idx:
        u_col = col_idx["stereo_disp_u_mm"]
        v_col = col_idx["stereo_disp_v_mm"]
        w_col = col_idx["stereo_disp_w_mm"]
    else:
        u_col = col_idx["disp_u"]
        v_col = col_idx["disp_v"]
        w_col = col_idx["disp_w"]

    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    sx = np.rint(data[:, sx_col]).astype(np.int64)
    sy = np.rint(data[:, sy_col]).astype(np.int64)
    return sx, sy, data[:, u_col], data[:, v_col], data[:, w_col]


def evaluate_solver(
    csv_path: Path,
    u_gt: np.ndarray,
    v_gt: np.ndarray,
    w_gt: np.ndarray,
    interior_mask: np.ndarray,
) -> dict[str, float | int]:
    sx, sy, u_dic, v_dic, w_dic = load_stereo_csv(csv_path)
    h, w = interior_mask.shape
    in_bounds = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    is_int = np.zeros(len(sx), dtype=bool)
    is_int[in_bounds] = interior_mask[sy[in_bounds], sx[in_bounds]]

    gt_u = np.full(len(sx), np.nan)
    gt_v = np.full(len(sx), np.nan)
    gt_w = np.full(len(sx), np.nan)
    gt_u[in_bounds] = u_gt[sy[in_bounds], sx[in_bounds]]
    gt_v[in_bounds] = v_gt[sy[in_bounds], sx[in_bounds]]
    gt_w[in_bounds] = w_gt[sy[in_bounds], sx[in_bounds]]

    valid_gt = is_int & np.isfinite(gt_u) & np.isfinite(gt_v) & np.isfinite(gt_w)
    valid_dic = (
        valid_gt
        & np.isfinite(u_dic)
        & np.isfinite(v_dic)
        & np.isfinite(w_dic)
    )

    n_int = int(valid_gt.sum())
    n_val = int(valid_dic.sum())
    if n_val == 0:
        return {
            "valid": 0,
            "interior": n_int,
            "rmse_u": float("nan"),
            "rmse_v": float("nan"),
            "rmse_w": float("nan"),
            "rmse_3d": float("nan"),
            "med_err": float("nan"),
            "max_err": float("nan"),
        }

    # OpenCV/pyvale camera frame has +X right, +Y down, +Z forward (-Z_world),
    # whereas Riley world frame has +X right, +Y up, +Z toward camera.
    du = u_dic[valid_dic] - gt_u[valid_dic]
    dv = (-v_dic[valid_dic]) - gt_v[valid_dic]
    dw = (-w_dic[valid_dic]) - gt_w[valid_dic]
    err_3d = np.sqrt(du * du + dv * dv + dw * dw)

    return {
        "valid": n_val,
        "interior": n_int,
        "rmse_u": float(np.sqrt(np.mean(du * du))),
        "rmse_v": float(np.sqrt(np.mean(dv * dv))),
        "rmse_w": float(np.sqrt(np.mean(dw * dw))),
        "rmse_3d": float(np.sqrt(np.mean(err_3d * err_3d))),
        "med_err": float(np.median(err_3d)),
        "max_err": float(np.max(err_3d)),
    }


def main() -> None:
    roi_path = OUT_DIR / "roi_mask_3d.bin"
    roi = np.fromfile(roi_path, dtype=np.uint8).reshape(2056, 2464) > 0
    half_ss = SUBSET_SIZE // 2
    interior = binary_erosion(
        roi, structure=np.ones((2 * half_ss + 1, 2 * half_ss + 1), dtype=bool)
    )

    rows: list[dict[str, object]] = []
    print(
        f"{'Case':<42} | {'Solver':<16} | {'Valid/Int':<11} | "
        f"{'RMSE_u':>8} {'RMSE_v':>8} {'RMSE_w':>8} {'RMSE_3d':>8} | "
        f"{'MedErr':>8} {'MaxErr':>8} (mm)"
    )
    print("-" * 130)

    for case_label, truth_name in CASES:
        truth_dir = OUT_DIR / truth_name
        if not truth_dir.exists():
            warnings.warn(f"Missing truth dir: {truth_dir}")
            continue
        u_gt, v_gt, w_gt = load_disptruth_3d(truth_dir)

        solver_entries: list[tuple[str, Path]] = []
        for solver in FELIX_SOLVERS:
            p = (
                OUT_DIR
                / "felix_dic_3d"
                / f"{case_label}_{solver}"
                / "dic_results_frame1.csv"
            )
            solver_entries.append((f"felix:{solver}", p))

        pyvale_dir = OUT_DIR / "pyvale_dic_3d" / case_label
        pyvale_csvs = sorted(pyvale_dir.glob("dic_results_*.csv"))
        if pyvale_csvs:
            solver_entries.append(("pyvale:rg", pyvale_csvs[-1]))

        for solver_name, csv_path in solver_entries:
            if not csv_path.exists():
                warnings.warn(f"Missing {csv_path}")
                continue
            st = evaluate_solver(csv_path, u_gt, v_gt, w_gt, interior)
            print(
                f"{case_label:<42} | {solver_name:<16} | "
                f"{st['valid']:>5}/{st['interior']:<5} | "
                f"{st['rmse_u']:>8.5f} {st['rmse_v']:>8.5f} "
                f"{st['rmse_w']:>8.5f} {st['rmse_3d']:>8.5f} | "
                f"{st['med_err']:>8.5f} {st['max_err']:>8.5f}"
            )
            rows.append({"case": case_label, "solver": solver_name, **st})

    out_csv = OUT_DIR / "dicstress_accuracy_3d.csv"
    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {out_csv}")


if __name__ == "__main__":
    main()
