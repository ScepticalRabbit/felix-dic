# Felix DIC — HIP GPU Backend Overview & Build Guide

Felix includes an AMD ROCm/HIP GPU backend for 2D Digital Image Correlation (DIC), exposed via the `.raster_gpu` and `.raster_repair_gpu` correlation strategies.

---

## Architecture Overview

The GPU backend is compiled as a static HIP object (`felix_hip.o`) by `hipcc` during `zig build` and linked into the Zig engine through a minimal C ABI boundary (`felix_hip.h` translated with `b.addTranslateC`).

### Source Layout (`src/felix/hip/`)

| File | Role |
| --- | --- |
| `hip_backend.zig` | Zig-side wrapper around the C ABI (`felix_hip_c`), marshalling buffers, precision modes, and error codes. |
| `felix_hip.h` | C ABI header defining GPU structs, enums, and entry points. |
| `felix_hip.hip` | Top-level HIP host/device orchestration, memory transfers, kernel launches, and repair-wave scheduling. |
| `gaussian_hip.hpp` | On-device separable horizontal + vertical Gaussian pre-filtering (`image_filter_kernel > 1`). |
| `bspline_hip.hpp` | On-device bicubic B-spline prefilter and evaluator. |
| `hermite_hip.hpp` | On-device cubic Hermite prefilter and evaluator. |
| `multiwindow_hip.hpp` | Multi-window FFT seeding (`SeedStrategy.fft_multi_win`) powered by `hipFFT`. |
| `icgn_hip.hpp` | Workgroup-parallel `ICGN` and `FALM` solvers templated over `N = 2, 6, 12` (`RIGID`, `AFFINE`, `QUAD`) and `SSD`/`NSSD`/`ZNSSD` criteria. |

### Supported Capabilities

- **Strategies**: `.raster_gpu` and `.raster_repair_gpu` (2D DIC).
- **Precision modes**: `.pure_f32`, `.pure_f64`, `.hybrid_fft_f32`, and `.hybrid_solv_mixed` (`f32` image/interpolation with `f64` Hessian/accumulation).
- **Interpolation & filtering**: B-spline, Hermite cubic, and on-device Gaussian pre-filtering.
- **Criteria, shape functions & optimizers**: `SSD`, `NSSD`, `ZNSSD`; `RIGID`, `AFFINE`, `QUAD`; `ICGN` and `FALM`.
- **Current scope / remaining parity items** (tracked in `log/gpu_todo.md`): single-window FFT seeding (`fft_single_win`), incremental reference image updates, multi-frame persistent VRAM context caching, and 3D stereo DIC.

---

## Setting Up ROCm / HIP

### Requirements

- **ROCm** installed (default path `/opt/rocm`) with:
  - `hipcc` compiler (`<rocm-path>/bin/hipcc`)
  - `libamdhip64` runtime library
  - `libhipfft` FFT library
- User permissions to access `/dev/kfd` and `/dev/dri` (typically membership in the `render` and `video` groups on Linux).

### Finding Your Target GPU Architecture

Query your GPU's LLVM offload architecture (`gfx*`) with `rocminfo`:

```shell
rocminfo | grep -m 1 "Name:.*gfx"
```

Common examples: `gfx1103` (Radeon 780M/890M iGPU, default in `build.zig`), `gfx1100` (RX 7900), `gfx1030` (RX 6800/6900), `gfx90a` (MI200), `gfx942` (MI300).

Verify that `hipcc` and `hipfft` are available:

```shell
/opt/rocm/bin/hipcc --version
ls /opt/rocm/lib/libamdhip64.so /opt/rocm/lib/libhipfft.so
```

---

## Building & Testing for a Target GPU

GPU support is controlled by three `build.zig` options:

| Option | Default | Description |
| --- | --- | --- |
| `-Dgpu=true` | `false` | Enable the HIP GPU backend for general Felix Zig targets (examples, benchmarks, runners). |
| `-Dgpu-arch=<arch>` | `gfx1103` | AMD GPU offload architecture passed to `hipcc --offload-arch=<arch>`. |
| `-Drocm-path=<path>` | `/opt/rocm` | Root directory of the ROCm installation. |

### Run the GPU Test Suite

`test-gpu` always links the HIP backend; pass `-Dgpu-arch` (and `-Drocm-path` if non-default) for your hardware:

```shell
zig build test-gpu -Dgpu-arch=gfx1103
```

For an optimised verification run:

```shell
zig build test-gpu -Doptimize=ReleaseSafe -Dgpu-arch=gfx1103 -Drocm-path=/opt/rocm
```

### Build GPU-Enabled Binaries & Benchmarks

To build any Felix executable (e.g. `bench-ex04` or `dicperf`) with the GPU backend enabled:

```shell
zig build bench-ex04 -Doptimize=ReleaseFast -Dgpu=true -Dgpu-arch=gfx1103
```

Or use the `dicperf` helper script to build `dicperf/run_dicperf`:

```shell
.venv/bin/python dicperf/compile_felix.py --gpu-arch gfx1103 --rocm-path /opt/rocm
```
