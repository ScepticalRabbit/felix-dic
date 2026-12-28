# Felix DIC — 2D GPU Performance Comparison Report (`dicperf` 5MPx)

**Date:** 2026-12-27  
**Benchmark Suite:** `./dicperf/` (plate-with-a-hole tension, 4 px hard-disk speckles, 1 px Gaussian PSF, DIC Challenge 2.0 heteroscedastic noise 1–8 GL)

---

## 1. Hardware & Build Configuration

- **CPU:** AMD Ryzen 7 8845HS (8C/16T), benchmarked at **8 threads**
- **GPU:** AMD Radeon 780M iGPU (`gfx1103`, RDNA3, 12 CUs) — discrete-GPU memory discipline (explicit VRAM buffers, pinned host staging, no zero-copy shortcuts)
- **Toolchain:** Zig 0.17.1 (`ReleaseFast`, `-Dsimd-vector-width=8`, `-Drg-simd-width=4`, `-Dbspline-simd=outer`, `-Dgpu=true`, `-Dgpu-arch=gfx1103`), ROCm 7.2.4 (`hipcc`, `hipFFT`)
- **Workload:** Sony IMX250/264 5MPx (`2464 × 2056`), **8 deformed frames** (+ 1 reference), `subset_size = 31`, `subset_step = 15` (**19,000 subsets/frame**, `18,851 / 19,000` valid across all solvers), `ZNSSD`, `AFFINE`, `ICGN`, `BSPLINE`, `threshold = 0.9`

---

## 2. 2D Performance Comparison (`pyvale` vs Felix CPU SIMD vs Felix GPU)

### A. Pure `.fft_multi_win` (Multi-Window FFT Initial Guess on Every Frame)

| Implementation | Valid / Total | 8-Frame Total (ms) | Steady-State / Frame | Speedup vs `pyvale MULTIWINDOW_RG` |
|---|---:|---:|---:|---:|
| `pyvale MULTIWINDOW_RG` (8T CPU) | 18,851 / 19,000 | **7,008.6 ms** (min 7,002.9 / max 7,019.4) | ~876 ms | 1.00× (baseline) |
| `felix reliability_simd` (8T CPU) | 18,851 / 19,000 | **4,286.0 ms** | ~536 ms | 1.64× |
| `felix rast_rel_simd` (8T CPU) | 18,851 / 19,000 | **3,613.0 ms** | ~452 ms | 1.94× |
| **`felix raster_repair_gpu` (12-CU iGPU)** | **18,851 / 19,000** | **3,466.8 ms** | **~245–257 ms** | **2.02×** |

### B. `.fft_multi_win_then_prev_frame` (Temporal Seeding on Frames 2–8)

*(3-run median / min / max; `pyvale MULTIWINDOW_RG` does not expose temporal seeding and is shown as the baseline.)*

| Implementation | Valid / Total | 8-Frame Median (ms) | Min / Max (ms) | Steady-State / Frame | Speedup vs `pyvale MULTIWINDOW_RG` |
|---|---:|---:|---:|---:|---:|
| `pyvale MULTIWINDOW_RG` (baseline) | 18,851 / 19,000 | **7,008.6 ms** | 7,002.9 / 7,019.4 | ~876 ms | 1.00× |
| `felix reliability_simd` (8T CPU) | 18,851 / 19,000 | **4,426.1 ms** | 4,267.3 / 4,522.6 | ~553 ms | 1.58× |
| `felix rast_rel_simd` (8T CPU) | 18,851 / 19,000 | **3,595.9 ms** | 3,534.5 / 3,605.7 | ~450 ms | 1.95× |
| **`felix raster_repair_gpu` (12-CU iGPU)** | **18,851 / 19,000** | **2,336.5 ms** | **2,323.8 / 2,383.6** | **~98–105 ms** | **3.00×** |

---

## 3. GPU Optimization Progression (`raster_repair_gpu`, 5MPx 2D, 8 Frames)

| Stage | 8-Frame Total | Steady-State Frame (2–8) | GPU Compute / Frame (2–8) | Speedup vs GPU Baseline |
|---|---:|---:|---:|---:|
| **Baseline** (`f64`, per-frame alloc/FFT) | 14,043.7 ms | ~1,200–1,900 ms | ~1,170–1,870 ms | 1.00× |
| **Phase 1 (`GpuWorkspace`)** — cached `hipfftHandle` plans, grow-only VRAM, pinned staging, ref `d_coeff_ref` persistence | 11,831.3 ms | ~1,035–1,076 ms | ~1,000–1,040 ms | 1.19× |
| **+ `f32` `hipFFT`** (`fft_precision = .f32` default) | *(cold JIT)* | ~714–764 ms | ~690–733 ms | ~1.8× steady |
| **+ Mixed Precision (`f32` B-spline/IC-GN)** — pure `.fft_multi_win` | **3,466.8 ms** | **~245–257 ms** | **~188–197 ms** | **4.05×** |
| **+ Temporal Seeding (`.fft_multi_win_then_prev_frame`)** | **2,336.5 ms** | **~98–105 ms** | **~72–77 ms** | **6.01×** |

---

## 4. Steady-State Per-Frame GPU Stage Breakdown (Frames 2–8)

Recorded via monotonic host + `hipDeviceSynchronize()` stage timers to `./out/gpu_perf/gpu_profile_20261227_210432_5MPx_2d_raster_repair_gpu.csv`:

| Stage | Pure `.fft_multi_win` (ms) | `.fft_multi_win_then_prev_frame` (ms) |
|---|---:|---:|
| **Host I/O + prep** (`host_total_ms`) | 25.7 – 32.1 | 26.0 – 28.0 |
| **Transfers** (`h2d_ms` + `d2h_ms`) | 2.3 – 2.6 | 2.4 – 2.6 |
| **B-spline prefilter** (`bspline_ms`) | 13.3 – 17.4 | 11.3 – 20.5 |
| **`hipFFT` plan create/destroy** (`fft_plan_ms`) | 0.000 | 0.000 |
| **`hipFFT` multi-window exec** (`fft_exec_ms`) | 137.8 – 148.2 | 0.000 |
| **IC-GN raster kernel** (`icgn_ms`) | 32.2 – 34.6 | ~33 – 55 |
| **Wavefront repair** (`repair_ms`) | 0.5 – 1.3 | 0.5 – 1.3 |
| **Alloc / sync overhead** (`gpu_alloc_sync_ms`) | 25.8 – 29.3 | ~1 – 23 |
| **Steady-State End-to-End Frame** | **244.8 – 257.2 ms** | **~98 – 105 ms** |

*(Frame 1 includes one-time `~1,141 ms` `hipfftPlanMany` initialization, which is amortized over longer frame sequences.)*

---

## 5. Parity & Verification

- **Valid subset count:** `18,851 / 19,000` across `pyvale MULTIWINDOW_RG`, `felix rast_rel_simd`, `felix reliability_simd`, and `felix raster_repair_gpu`.
- **Displacement field parity:** Visualised via `dicperf/run_dic_2d_felix_check.py` (saved to git-ignored `dicperf/out/dispfields_5MPx_2d/`), showing `RMSE = 1.19e-3 px` (`v`) between `felix raster_repair_gpu` and `pyvale MULTIWINDOW_RG` on noisy hard-disk speckle images.
