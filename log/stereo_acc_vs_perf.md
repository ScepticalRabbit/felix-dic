# 3D Stereo DIC: Accuracy vs Performance Log

## Setup
- **Build**: `ReleaseFast`, `-Dsimd-vector-width=8 -Drg-simd-width=4 -Dbspline-simd=outer`, 6 threads.
- **DIC Config**: `subset_size=31`, `subset_step=15`, `max_disp=600`, `ZNSSD`, `AFFINE`, `ICGN`, `threshold=0.9`, `max_iter=24`, `out_of_frame=.skip_centre`.
- **Test Case**: 3D plate-with-hole (`HEX20` plasticity, 5° out-of-plane top-edge twist, 20° off-axis stereo, lighting gradient + heteroscedastic noise `sigma=1..8 GL`), `tension_shear_stressmed_grad_stereo_noise` (`max|u|=1.403, max|v|=0.978, max|w|=0.527 mm`, 19,008 interior subsets).
- **Reference**: `pyvale` C++ `dic.calculate_3d` (`MULTIWINDOW_RG`, 6 threads) and Riley world-space ground truth (`*_stereo_disptruth/`).

---

## Baseline (Before Cross-Camera SIMD / `StereoSeedStrategy`)
- `correlate3dCore` ran scalar `runSinglewindowRgStereo` on every frame regardless of `CorrStrategy`.
- `felix:reliability_simd` (temporal SIMD, stereo scalar): **1706.6 ms** (1.64× vs `pyvale:rg`).
- `pyvale:rg` (C++): **2798.7 ms** (median of 3 runs: 2827.0, 2792.0, 2798.7 ms).

---

## Slice A — Isolating `StereoSeedStrategy` (`CorrStrategy = .reliability_simd`)

| `StereoSeedStrategy` | Run 1 (ms) | Run 2 (ms) | Run 3 (ms) | Median (ms) | Speedup vs `pyvale` | Valid / Int | `RMSE_u` (mm) | `RMSE_v` (mm) | `RMSE_w` (mm) | `RMSE_3d` (mm) | `MaxErr` (mm) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `epipolar_then_prev_frame` | 1143.0 | 1143.9 | 1153.9 | **1143.9** | **2.45×** | 18030 / 19008 | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |
| `epipolar_fft` | 1164.4 | 1421.6 | 1161.2 | 1164.4 | 2.40× | 18030 / 19008 | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |
| `fft_multi_win_then_prev_frame` | 1691.2 | 1788.8 | 1647.9 | 1691.2 | 1.65× | 18030 / 19008 | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |
| `fft_multi_win` | 2402.3 | 2123.4 | 2115.4 | 2123.4 | 1.32× | 18030 / 19008 | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |
| `pyvale:rg` (C++, `epipolar_fft`) | 2827.0 | 2792.0 | 2798.7 | 2798.7 | 1.00× | 18030 / 19008 | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |

### Findings & Recommendation
1. **Identical accuracy across all 4 strategies**: Every variant matches `pyvale:rg` to 5 decimal places (`0.13 µm` in `u`, `0.09 µm` in `v`, `0.30 µm` in `w`, `18030/19008` valid subsets).
2. **SIMD cross-camera RG alone cut ~540 ms**: Moving `cam0 → cam1` from scalar RG to `W=4` SIMD RG (`epipolar_fft`) dropped total time from `1706.6 ms` to `1164.4 ms` (**2.40× faster than `pyvale` C++**).
3. **Best accuracy vs performance tradeoff**: **`epipolar_then_prev_frame`** (`1143.9 ms`, **2.45× faster than `pyvale` C++**). It avoids re-running epipolar FFT on deformed frames AND provides a dense per-subset warm start `(p_prev_r + Δtemp)` on frame 1+, which also enables all raster/repair `CorrStrategy` variants (`raster_simd`, `raster_repair`, `rast_rel_simd`) to run on the cross-camera pass in Slice B.
4. **Seedless alternative**: `fft_multi_win_then_prev_frame` (`1691.2 ms`) pays a one-time `~530 ms` multiwindow FFT cost on frame 0 to eliminate the need for any user seed point, then amortises to zero extra FFT cost on frame 1+.

---

## Slice B — All 6 `CorrStrategy` × `{epipolar_fft, epipolar_then_prev_frame}`

(`tension_shear_stressmed_grad_stereo_noise`, 6 threads, median of 3 runs; `pyvale:rg` baseline = **2798.7 ms**)

### `stereo_seed_strategy = .epipolar_fft`

| `CorrStrategy` | Median (ms) | Speedup vs `pyvale` | Valid / Int | `RMSE_u` (mm) | `RMSE_v` (mm) | `RMSE_w` (mm) | `RMSE_3d` (mm) | `MaxErr` (mm) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raster` | 2122.2 | 1.32× | 17955 / 19008 | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |
| `raster_simd` | **1082.6** | **2.59×** | 17955 / 19008 | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |
| `raster_repair` | 1222.6 | 2.29× | **18030 / 19008** | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |
| `rast_rel_simd` | **1124.2** | **2.49×** | **18030 / 19008** | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |
| `reliability` | 2033.6 | 1.38× | **18030 / 19008** | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |
| `reliability_simd` | 1144.5 | 2.45× | **18030 / 19008** | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |

### `stereo_seed_strategy = .epipolar_then_prev_frame`

| `CorrStrategy` | Median (ms) | Speedup vs `pyvale` | Valid / Int | `RMSE_u` (mm) | `RMSE_v` (mm) | `RMSE_w` (mm) | `RMSE_3d` (mm) | `MaxErr` (mm) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raster` | 2990.1 | 0.94× | 8388 / 19008 | 0.00014 | 0.00012 | 0.00075 | 0.00077 | 0.01456 |
| `raster_simd` | 1223.5 | 2.29× | 7973 / 19008 | 0.00013 | 0.00010 | 0.00029 | 0.00033 | 0.00214 |
| `raster_repair` | 1375.9 | 2.03× | **18030 / 19008** | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |
| `rast_rel_simd` | 1391.2 | 2.01× | **18030 / 19008** | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |
| `reliability` | 2021.4 | 1.38× | **18030 / 19008** | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |
| `reliability_simd` | **1151.7** | **2.43×** | **18030 / 19008** | 0.00013 | 0.00009 | 0.00030 | 0.00034 | 0.00272 |

### Key Slice B Findings
1. **Fastest full-recovery stereo solver**: `rast_rel_simd` + `epipolar_fft` (**1124.2 ms**, **2.49× faster than `pyvale` C++**) and `reliability_simd` + `epipolar_fft` / `epipolar_then_prev_frame` (**1144.5 / 1151.7 ms**, **2.45× / 2.43× faster**), all with exact 5-decimal-place parity (`0.00034 mm` 3D RMSE, `18030 / 19008` valid).
2. **Why `raster` / `raster_simd` dropped ~10k subsets on `epipolar_then_prev_frame`**: The rigid warm start `warm_u = u_ref_r + u_temp` omits both the 20° perspective affine stretch from `results_ref_r.p` and the out-of-plane `w` parallax shift (`±0.52 mm` twist → `±17 px` horizontal shift in `cam1`). Passing the full affine `results_ref_r.p` into Pass 0 would help, and **`raster_repair` / `rast_rel_simd` already recovered 100% of those 10,000+ subsets** (`18030 / 19008`, `0.00034 mm` RMSE).
