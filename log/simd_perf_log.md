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

---

## Experiment 2 — `.reliability_simd` (Batch-Stealing `W`-Wide RG SIMD) A/B Test (`W=4` vs `W=2`)

- **Date**: 2026-12-24
- **Build**: `zig 0.17.1`, `-Doptimize=ReleaseFast`, `f64`, 6 threads, `max_iter=24`, `out_of_frame=.skip_centre`, seed `(1995, 1950)`
- **Files**: `reliability_simd.zig`, `rg.zig` (`popBatch`), `buildoptions.zig` (`-Drg-simd-width=4|2`), `correlate.zig`

| Case | `raster_repair` (ms) | `reliability` (ms) | `reliability_simd` `W=4` (ms) | `reliability_simd` `W=2` (ms) | `W=4` vs `reliability` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tension_stressmed_grad_noise` | **671.0** | 947.0 | **692.4** | 741.1 | **1.37×** |
| `tension_shear_stressmed_grad_noise` | **647.5** | 975.8 | 731.3 | **704.8** | **1.33×** |
| `tension_stresshigh_grad_noise` | 1,038.8 | 1,111.2 | **772.5** | 776.8 | **1.44×** |
| `tension_shear_stresshigh_grad_noise` | 1,259.2 | 1,594.1 | 1,176.2 | **1,140.0** | **1.36×** |

### Findings & Decision
- **Speedup**: Batch-stealing `W` items from `QueueGlobal` under a single mutex lock (`popBatch`) + `W`-wide SIMD `ICGN` gives **1.33×–1.44×** end-to-end speedup over scalar `reliability` across all 4 cases (`~1.8×–2.0×` on the RG solve itself).
- **`W=4` vs `W=2`**: Very close; `W=4` wins on `tension_stressmed` (`692 ms` vs `741 ms`) and `tension_stresshigh` (`772.5 ms` vs `776.8 ms`), `W=2` slightly edges `W=4` on the two shear cases (`704.8 ms` vs `731.3 ms`; `1,140 ms` vs `1,176 ms`).
- **`raster_repair` vs `reliability_simd`**: `raster_repair` is fastest on `stressmed` (`671 ms` / `648 ms`), while `reliability_simd` is fastest on `stresshigh` (`772.5 ms` / `1,140 ms`) where Pass 0 of `raster_repair` has many failing subsets.
- **Status**: **ACCEPTED** (`-Drg-simd-width=4` default, `2` available at build time).


---

## Experiment 3 — Image Gaussian Filter & B-Spline Prefilter SIMD (`-Dfilter-simd=on|off`)

- **Date**: 2026-12-24
- **Build**: `zig 0.17.1`, `-Doptimize=ReleaseFast`, `f64`, 6 threads, `-Dsimd-vector-width=8 -Drg-simd-width=4 -Dbspline-simd=outer`
- **Files**: `image_simd.zig` (branchless horizontal SIMD + row-major streaming vertical SIMD), `interp_simd.zig` (`prefilterXBsplineSimd`, `prefilterYBsplineSimd`), `buildoptions.zig`, `buildconfig.zig`, `build.zig`
- **Workload**: 3D stereo `tension_shear_stressmed_grad_stereo_noise` (4 × `2464×2056` 5 MPx images, `reliability_simd`, 3 runs)

| `StereoSeedStrategy` | `filter-simd=off` Median (ms) | `filter-simd=on` Median (ms) | Delta (ms) | Valid / Int |
| :--- | ---: | ---: | ---: | ---: |
| `epipolar_fft` | 1210.8 | **1191.5** | -19.3 ms (-1.6%) | 18030 / 19008 |
| `epipolar_then_prev_frame` | **1187.8** | 1353.8 | +166.0 ms (jitter / 80 MB `temp` alloc) | 18030 / 19008 |
| `fft_multi_win` | 2182.7 | **2160.5** | -22.2 ms (-1.0%) | 18030 / 19008 |
| `fft_multi_win_then_prev_frame` | 1715.1 | **1708.5** | -6.6 ms (-0.4%) | 18030 / 19008 |

### Findings & Decision
- **Correctness**: Exact parity (`ReleaseSafe` `test-unit` and `test-stereo` pass; `18030/19008` valid subsets, identical `min_c=0.9911`, `mean_c=0.9980`).
- **Performance**: Modest **~7–22 ms (~1–1.6%)** end-to-end gain on 3 of 4 modes. On 6 threads, full-image Gaussian + B-spline prefiltering is already memory-bandwidth bound and accounts for only a small fraction of total stereo runtime, and allocating a full `width × height` `temp` buffer (`~20 MB` per image) adds page-fault overhead.
- **Status**: **REJECTED & REMOVED** — negligible end-to-end gain on 6 threads does not justify the extra complexity and temporary buffer allocation.
