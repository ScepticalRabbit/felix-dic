# Felix DIC — Developer Testing & Benchmarking Guide

This guide covers setting up and running the CPU test suites, HIP GPU test suite, `dicstress` accuracy/stress-test suite, and `dicperf` CPU vs. GPU performance benchmark suite from a clean clone.

---

## CPU Tests

### Prerequisites

- **Zig 0.17.1** and system **`libtiff`**.
- Local checkout of [`lagomath`](https://github.com/Computer-Aided-Validation-Laboratory/lagomath) at `../lagomath` (as configured in `build.zig.zon`).
- For parity tests and demos that use `pyvale` datasets, a Python 3.11+ virtual environment (e.g. `.venv`) with `pyvale` installed.

Prepare the `pyvale` reference datasets before running the parity suites:

```shell
.venv/bin/python scripts/prep_pyvale_examples.py
```

### Test Suites

| Build Step | Source | Description |
| --- | --- | --- |
| `test-unit` (alias `test`) | `src/felix/zig/felix.zig` | Native unit tests and synthetic 2D/3D DIC kernel tests (no external datasets required). |
| `test-parity` | `src/test_parity.zig` | 2D DIC parity vs. `pyvale`: `SSD`/`NSSD`/`ZNSSD`, `RIGID`/`AFFINE`/`QUAD`, raster & reliability-guided variants, single/multi-window FFT seeding, filtering, and all `PrecisionMode` variants (`.pure_f32`, `.pure_f64`, `.hybrid_fft_f32`, `.hybrid_solv_mixed`). |
| `test-strain` | `src/test_strain_parity.zig` | 2D/3D strain parity vs. `pyvale`: partial-window thresholds, boundary rank/threading, invalid-input error checks, and all 30 strain formulations/deformations plus principal strains. |
| `test-stereo` | `src/test_stereo_parity.zig` | 3D stereo DIC parity vs. `pyvale`: `AFFINE`/`QUAD`, `ICGN`/`FALM`, incremental updates, in-memory `f64` images, and `ex09` plate-with-hole 3D DIC-to-strain end-to-end. |

### Running CPU Tests

Run individual suites (defaults to `Debug` with SIMD enabled):

```shell
zig build test-unit
zig build test-parity
zig build test-strain
zig build test-stereo
```

Useful build options for verification:

```shell
# ReleaseSafe verification
zig build test-unit -Doptimize=ReleaseSafe
zig build test-parity -Doptimize=ReleaseSafe

# Scalar fallback (SIMD disabled)
zig build test-unit -Dsimd=off

# Explicit SIMD configuration
zig build test-parity -Doptimize=ReleaseSafe -Dsimd-vector-width=8 -Dbspline-simd=outer -Drg-simd-width=4
```

---

## GPU Tests

The GPU backend targets AMD ROCm/HIP (`src/felix/hip/`) and implements `.raster_gpu` and `.raster_repair_gpu` 2D DIC strategies.

### Prerequisites

- **ROCm / HIP toolchain** (`hipcc`, `libamdhip64`, `libhipfft`) installed (default `/opt/rocm`).
- Compatible AMD GPU; pass your target offload architecture with `-Dgpu-arch=<arch>` (default `gfx1103`).
- `pyvale` reference datasets prepared (`scripts/prep_pyvale_examples.py`) for the plate-with-hole and DIC Challenge 2.0 tests.

### Test Suite (`src/test_gpu.zig`)

`zig build test-gpu` runs 18 HIP GPU tests covering:

- **Low-level HIP kernels**: device smoke add (`hip_smoke_add`), `hipFFT` round-trip (`hip_smoke_fft_roundtrip`), B-spline prefilter (`hip_bspline_prefilter_parity`), Hermite cubic interpolation (`hip_hermite_cubic_parity`), and separable Gaussian blur (`hip_gaussian_filter_parity`).
- **Synthetic 2D DIC parity**: rigid/affine warps, intensity scaling, pre-filtering, out-of-frame/chunking, and sparse repair-wave recovery (`hip_synthetic_*`, `hip_sparse_repair_wave_recovery`).
- **Real/benchmark datasets**: plate-with-hole multiframe, temporal seeding & partial subsets, and DIC Challenge 2.0 (`hip_plate_with_hole_*`, `hip_dic_challenge_*`).
- **Precision & solver parity**: all four `PrecisionMode` variants on synthetic and DIC Challenge data, `SSD`/`NSSD` criteria, `RIGID`/`QUAD` shape functions, `FALM` optimizer, and unsupported-config error handling.

### Running GPU Tests

```shell
# Default ROCm path (/opt/rocm) and arch (gfx1103)
zig build test-gpu

# Custom ROCm path, GPU architecture, and ReleaseSafe build
zig build test-gpu -Doptimize=ReleaseSafe -Drocm-path=/opt/rocm -Dgpu-arch=gfx1103
```

---

## DIC Stress Tests

`dicstress` (`./dicstress/`) is a synthetic large-deformation plasticity accuracy and stress-test suite built with `rabbit-fem` (finite-strain isotropic plasticity) and `riley-raster` (procedural Perlin speckles, illumination gradients via `ShaderPipe`, exact pixel-space `NodalShader` ground truth, and DIC Challenge 2.0 heteroscedastic noise).

### Cases

- **2D Plane-Stress (`QUAD8`, 5 MPx pinhole camera)**:
  - `platehole2d_plas_tension.i`: uniaxial plastic tension.
  - `platehole2d_plas_tension_shear.i`: combined plastic tension + shear.
- **3D Stereo (`HEX20`, 20° off-axis stereo cameras)**:
  - `platehole3d_plas_tension.i`: 3D plastic tension with out-of-plane deformation.
  - `platehole3d_plas_tension_shear.i`: 3D combined tension + shear with out-of-plane bending.

All generated meshes, Exodus files, TIFFs, CSVs, and binaries are written to `dicstress/out/` (and `dicstress/run_dicstress`) and are git-ignored.

### Running from a Clean Clone

Prerequisites: Zig 0.17.1, `libtiff`, and a Python 3.11+ `.venv` with `rabbit-fem`, `riley-raster`, `numpy`, `scipy`, `pillow`, and `matplotlib`.

1. **Compile the `run_dicstress` binary (`ReleaseFast`)**:

   ```shell
   .venv/bin/python dicstress/compile_felix.py
   ```

2. **Run the 2D workflow**:

   ```shell
   .venv/bin/python dicstress/run_fe_2d.py --threads 4
   .venv/bin/python dicstress/run_riley_2d_speckle.py --threads 4
   .venv/bin/python dicstress/run_riley_2d_disp.py --threads 4
   .venv/bin/python dicstress/run_addnoise_2d.py
   .venv/bin/python dicstress/run_dicstress_2d.py --runs 3 --all-solvers --save-csvs
   ```

3. **Run the 3D stereo workflow**:

   ```shell
   .venv/bin/python dicstress/run_fe_3d.py --threads 4
   .venv/bin/python dicstress/run_riley_3d_speckle.py --threads 4
   .venv/bin/python dicstress/run_riley_3d_disp.py --threads 4
   .venv/bin/python dicstress/run_addnoise_3d.py
   .venv/bin/python dicstress/run_dicstress_3d.py --runs 3 --all-solvers --save-csvs
   ```

Outputs include `dicstress/out/dicstress_accuracy.csv` (RMSE, bias, percentiles, max error vs. ground truth) and `dicstress/out/dicstress_perf.csv` (median/min/max wall times and speedups).

---

## DIC Performance Tests

`dicperf` (`./dicperf/`) benchmarks 2D and 3D DIC throughput and accuracy across `pyvale` and Felix (CPU SIMD and HIP GPU) on synthetic plate-with-hole plasticity datasets at multiple sensor resolutions.

### Cases

- **Resolutions & default frame counts**:
  - `5MPx` (`2464 x 2056`, default 8 frames)
  - `24MPx` (`5320 x 4600`, default 4 frames)
- **Modes**: `2d` (`platehole2d_plas_tension.i`) and `3d` (`platehole3d_plas_tension.i`).
- **Implementations compared**:
  - `pyvale_MULTIWINDOW_RG` (baseline)
  - `felix_rast_rel_simd` (CPU)
  - `felix_reliability_simd` (CPU)
  - `felix_raster_repair_gpu` (HIP GPU, 2D)

### Running from a Clean Clone

Prerequisites: Zig 0.17.1, `libtiff`, ROCm/HIP (for GPU runs), and a Python 3.11+ `.venv` with `pyvale`, `rabbit-fem`, `riley-raster`, `numpy`, `scipy`, `pillow`, and `matplotlib`.

1. **Compile `dicperf/run_dicperf` with GPU support (`ReleaseFast`)**:

   ```shell
   .venv/bin/python dicperf/compile_felix.py --gpu-arch gfx1103 --rocm-path /opt/rocm
   ```

2. **Generate 2D and 3D FE solutions, speckle images, and noise**:

   ```shell
   # 2D datasets (5MPx and 24MPx)
   .venv/bin/python dicperf/run_fe_2d.py --threads 4
   .venv/bin/python dicperf/run_riley_2d_speckle.py --threads 4
   .venv/bin/python dicperf/run_addnoise_2d.py

   # 3D datasets (5MPx and 24MPx)
   .venv/bin/python dicperf/run_fe_3d.py --threads 4
   .venv/bin/python dicperf/run_riley_3d_speckle.py --threads 4
   .venv/bin/python dicperf/run_addnoise_3d.py
   ```

3. **(Optional) Run sanity checks** to verify displacement fields before timing:

   ```shell
   .venv/bin/python dicperf/run_dic_2d_felix_check.py
   .venv/bin/python dicperf/run_dic_3d_felix_check.py
   ```

4. **Run the full benchmark suite**:

   ```shell
   .venv/bin/python dicperf/run_all_dic_bench.py --runs 3 --threads 8
   ```

   You can filter by resolution or mode, e.g. `--res 5MPx --modes 2d`.

Summary CSVs are written to `dicperf/dic_perf_times/dic_perf_cpu_vs_gpu_time.csv` (median wall times in ms) and `dicperf/dic_perf_times/dic_perf_cpu_vs_gpu_mult.csv` (speedup multipliers vs. `pyvale_MULTIWINDOW_RG`).
