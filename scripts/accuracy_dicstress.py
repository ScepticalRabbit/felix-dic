"""Compute DIC displacement accuracy stats vs Riley _disptruth CSVs."""

from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion


REPO_ROOT = Path(__file__).resolve().parent.parent
DICSTRESS_OUT = REPO_ROOT / "dicstress" / "out"

CASES = (
    ("tension_stressmed_grad_noise", "tension_stressmed_2d_disptruth"),
    ("tension_shear_stressmed_grad_noise",
     "tension_shear_stressmed_2d_disptruth"),
    ("tension_stresshigh_grad_noise", "tension_stresshigh_2d_disptruth"),
    ("tension_shear_stresshigh_grad_noise",
     "tension_shear_stresshigh_2d_disptruth"),
)
STRATEGIES = ("raster", "raster_simd", "reliability")

CSV_FIELDS = (
    "case",
    "solver",
    "valid_subsets",
    "interior_subsets",
    "valid_pct",
    "dropped_subsets",
    "rmse_u_px",
    "rmse_v_px",
    "rmse_mag_px",
    "bias_u_px",
    "bias_v_px",
    "std_u_px",
    "std_v_px",
    "min_err_px",
    "q25_err_px",
    "median_err_px",
    "q75_err_px",
    "p95_err_px",
    "p99_err_px",
    "max_err_px",
)


def load_truth(truth_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    u_files = sorted(truth_dir.glob("*_field0.csv"))
    v_files = sorted(truth_dir.glob("*_field1.csv"))
    if not u_files or not v_files:
        warnings.warn(
            f"Missing _disptruth CSVs in {truth_dir}; skipping.",
            stacklevel=2,
        )
        return None
    u_gt = np.loadtxt(u_files[0], delimiter=",")
    v_gt = np.loadtxt(v_files[0], delimiter=",")
    return u_gt, v_gt


def evaluate_csv(
    case_label: str,
    solver: str,
    csv_path: Path,
    u_gt: np.ndarray,
    v_gt: np.ndarray,
    interior_mask: np.ndarray,
) -> dict[str, str | float | int]:
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    ss_x = np.rint(data[:, 0]).astype(int)
    ss_y = np.rint(data[:, 1]).astype(int)
    u_dic = data[:, 2]
    v_dic = data[:, 3]

    in_bounds = (
        (ss_y >= 0) & (ss_y < interior_mask.shape[0]) &
        (ss_x >= 0) & (ss_x < interior_mask.shape[1])
    )
    in_roi = np.zeros_like(in_bounds)
    in_roi[in_bounds] = interior_mask[ss_y[in_bounds], ss_x[in_bounds]]

    gt_u = np.full_like(u_dic, np.nan)
    gt_v = np.full_like(v_dic, np.nan)
    gt_u[in_roi] = u_gt[ss_y[in_roi], ss_x[in_roi]]
    gt_v[in_roi] = v_gt[ss_y[in_roi], ss_x[in_roi]]

    gt_valid = in_roi & np.isfinite(gt_u) & np.isfinite(gt_v)
    both_valid = gt_valid & np.isfinite(u_dic) & np.isfinite(v_dic)

    n_gt = int(gt_valid.sum())
    n_val = int(both_valid.sum())
    valid_pct = (100.0 * n_val / n_gt) if n_gt > 0 else 0.0
    nan = float("nan")

    if n_val == 0:
        return {
            "case": case_label,
            "solver": solver,
            "valid_subsets": 0,
            "interior_subsets": n_gt,
            "valid_pct": valid_pct,
            "dropped_subsets": n_gt,
            "rmse_u_px": nan,
            "rmse_v_px": nan,
            "rmse_mag_px": nan,
            "bias_u_px": nan,
            "bias_v_px": nan,
            "std_u_px": nan,
            "std_v_px": nan,
            "min_err_px": nan,
            "q25_err_px": nan,
            "median_err_px": nan,
            "q75_err_px": nan,
            "p95_err_px": nan,
            "p99_err_px": nan,
            "max_err_px": nan,
        }

    du = u_dic[both_valid] - gt_u[both_valid]
    dv = v_dic[both_valid] - gt_v[both_valid]
    err_mag = np.hypot(du, dv)
    q25, med, q75, p95, p99 = np.percentile(err_mag, [25, 50, 75, 95, 99])

    return {
        "case": case_label,
        "solver": solver,
        "valid_subsets": n_val,
        "interior_subsets": n_gt,
        "valid_pct": valid_pct,
        "dropped_subsets": n_gt - n_val,
        "rmse_u_px": float(np.sqrt(np.mean(du * du))),
        "rmse_v_px": float(np.sqrt(np.mean(dv * dv))),
        "rmse_mag_px": float(np.sqrt(np.mean(err_mag * err_mag))),
        "bias_u_px": float(np.mean(du)),
        "bias_v_px": float(np.mean(dv)),
        "std_u_px": float(np.std(du)),
        "std_v_px": float(np.std(dv)),
        "min_err_px": float(np.min(err_mag)),
        "q25_err_px": float(q25),
        "median_err_px": float(med),
        "q75_err_px": float(q75),
        "p95_err_px": float(p95),
        "p99_err_px": float(p99),
        "max_err_px": float(np.max(err_mag)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Felix DIC accuracy vs Riley _disptruth CSVs"
    )
    parser.add_argument(
        "--dic-dir",
        type=Path,
        default=DICSTRESS_OUT / "felix_dic",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=DICSTRESS_OUT / "dicstress_accuracy.csv",
    )
    parser.add_argument("--subset-size", type=int, default=31)
    args = parser.parse_args()

    roi_path = DICSTRESS_OUT / "roi_mask.bin"
    if not roi_path.exists():
        raise FileNotFoundError(f"Missing {roi_path}")
    roi_mask = (
        np.fromfile(roi_path, dtype=np.uint8)
        .reshape(2056, 2464)
        .astype(bool)
    )
    half_ss = args.subset_size // 2
    interior_mask = binary_erosion(roi_mask, iterations=half_ss)

    print(
        f"{'Case':<34} | {'Solver':<11} | {'Valid/Int':>11} | "
        f"{'RMSE_u':>7} | {'RMSE_v':>7} | {'MedErr':>7} | {'MaxErr':>7}"
    )
    print("-" * 100)

    rows: list[dict[str, str | float | int]] = []
    for case_label, truth_tag in CASES:
        truth = load_truth(DICSTRESS_OUT / truth_tag)
        if truth is None:
            continue
        u_gt, v_gt = truth

        for strat in STRATEGIES:
            sub_dir = args.dic_dir / f"{case_label}_{strat}"
            csvs = sorted(sub_dir.glob("dic_results_*.csv"))
            if not csvs:
                warnings.warn(
                    f"Missing DIC CSV in {sub_dir}; skipping.",
                    stacklevel=2,
                )
                continue
            row = evaluate_csv(
                case_label, strat, csvs[0], u_gt, v_gt, interior_mask
            )
            rows.append(row)
            print(
                f"{case_label:<34} | {strat:<11} | "
                f"{row['valid_subsets']:>5}/{row['interior_subsets']:<5} | "
                f"{row['rmse_u_px']:>7.4f} | {row['rmse_v_px']:>7.4f} | "
                f"{row['median_err_px']:>7.4f} | {row['max_err_px']:>7.4f}"
            )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[saved] {args.out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
