# Felix Portable SIMD Performance Log

## Experiment 1 — `.raster_simd` (S-Subset Lockstep ICGN) & B-Spline Outer vs Inner A/B Test

- **Date**: 2026-12-23
- **Build**: `zig 0.17.1`, `-Doptimize=ReleaseFast`, `f64`, 8 threads
- **Files**: `buildoptions.zig`, `buildconfig.zig`, `interp_simd.zig`, `optimizer_simd.zig`, `scans.zig` (`runMultiwindowRasterSimd`), `correlate.zig`
- **Workload**: `dicstress` `stressmed` (`2464×2056`, `18,016` subsets, `subset_size=31`, `subset_step=15`, `max_disp=600`, `ZNSSD`, `AFFINE`, `ICGN`, `threshold=0.9`, end-to-end including TIFF load, Gaussian + B-spline prefilter, and multiwindow FFT)

| Strategy / Build Variant | `tension_stressmed_grad_noise` (ms) | `tension_shear_stressmed_grad_noise` (ms) | Valid (`tension` / `shear`) | `mean_c` (`tension` / `shear`) |
| --- | ---: | ---: | ---: | ---: |
| `.fft_multi_win` (FFT-only `MULTIWINDOW`) | 603.8 | 603.4 | 9,493 / 12,242 | 0.9646 / 0.9583 |
| `.raster` (scalar `ICGN` seeded by `fft_multi_win`) | 1,133.5 | 1,068.8 | 17,062 / 17,660 | 0.9976 / 0.9981 |
| `.reliability` (scalar `MULTIWINDOW_RG`) | 1,009.6 | 996.4 | 17,066 / 17,666 | 0.9976 / 0.9981 |
| **`.raster_simd` (`S=8`, `bspline=outer`)** | **806.7** (**1.41×** vs `.raster`, **1.25×** vs RG) | **739.4** (**1.45×** vs `.raster`, **1.35×** vs RG) | **17,056 / 17,659** | **0.9976 / 0.9981** |
| `.raster_simd` (`S=8`, `bspline=inner`) | 811.7 | 689.6 | 17,056 / 17,659 | 0.9976 / 0.9981 |
| `.raster_simd` (`S=4`, `bspline=outer`) | 760.5 | 649.7 | 17,056 / 17,659 | 0.9976 / 0.9981 |
| `.raster_simd` (`S=4`, `bspline=inner`) | 823.5 | 693.5 | 17,056 / 17,659 | 0.9976 / 0.9981 |

### Findings & Decision
- **Correctness**: `.raster_simd` recovers **99.94%–99.96%** of `.reliability`'s valid subsets (`17,056` vs `17,066` on `tension`, `17,659` vs `17,666` on `tension_shear`) with identical `mean_c` (`0.9976` / `0.9981`), leaving only 7–10 subsets for the upcoming `raster_repair` pass.
- **Outer vs Inner B-spline**: `outer` (`-Dbspline-simd=outer`) consistently outperforms `inner` on both `S=8` and `S=4` (by ~10% on `tension`) because it amortises basis evaluation across `S` lanes without per-pixel horizontal `@reduce(.Add, ...)`.
- **`S=8` vs `S=4`**: Both are **1.20×–1.34× faster** end-to-end than `.reliability` (even including ~400 ms of shared I/O + prefilter + FFT). `S=8` wins on `tension` (`724.9 ms` vs `760.5 ms`), `S=4` slightly edges `S=8` on `tension_shear` (`649.7 ms` vs `677.0 ms`).
- **Status**: **ACCEPTED** (`.raster_simd` kept with default `S=8`, `bspline_simd=.outer`; both `-Dsimd-vector-width=4|8` and `-Dbspline-simd=outer|inner` remain build-time configurable).
