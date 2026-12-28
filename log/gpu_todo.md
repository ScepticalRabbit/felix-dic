# Felix DIC — GPU (HIP) Port TODO & Unported Features

This log tracks features from CPU Felix that have **not yet** been ported to the HIP GPU backend (`.raster_gpu` and `.raster_repair_gpu`).

## Image Preparation & Filtering
- [x] **GPU Gaussian pre-filtering** (`image_filter_kernel > 1`): Implemented on-device separable horizontal + vertical Gaussian blur in `gaussian_hip.hpp` and verified in `test_gpu.zig`.
- [x] **Hermite cubic interpolation** (`InterpRoutine.hermite`): Implemented on-device cubic Hermite prefilter and evaluator in `hermite_hip.hpp` and verified in `test_gpu.zig`.

## Correlation Criteria, Shape Functions & Optimizers
- [x] **SSD and NSSD criteria** (`CorrCrit.ssd`, `CorrCrit.nssd`): Implemented in `icgn_hip.hpp` and verified in `test_gpu.zig`.
- [x] **Rigid and quadratic shape functions** (`ShapeFunc.rigid`, `ShapeFunc.quad`): Implemented templated `N = 2, 6, 12` warps, Jacobians, and inverse composition in `icgn_hip.hpp` and verified in `test_gpu.zig`.
- [x] **FALM optimizer** (`OptimizerKind.falm`): Implemented `solveFalmWorkgroup` in `icgn_hip.hpp` and verified in `test_gpu.zig`.

## Seeding, Strategies & Workflows
- [x] **Single-window FFT seeding** (`SeedStrategy.fft_single_win`): Implemented single-level GPU FFT seeding in `correlate.zig` (`runGpuFrame`) and verified in `test_gpu.zig`.
- [x] **Incremental reference image updates** (`IncrementalCond != .off`): Implemented GPU incremental reference updates, ROI propagation, pyramid/grid rebuild, and workspace ref invalidation in `correlate.zig` / `felix_hip.hip`, verified in `test_gpu.zig` and `test_parity.zig`.
- [ ] **3D Stereo DIC on GPU**: Initial scope is 2D DIC only.
- [x] **Mixed-precision GPU mode** (e.g. `f32` image/interpolation with `f64` Hessian/accumulation): Implemented as `PrecisionMode.hybrid_solv_mixed` and verified in `test_gpu.zig`.
- [x] **Multi-frame persistent VRAM context**: Cached `hipfftHandle` plans, FFT scratch buffers, image/output buffers, and repair-wave scratch buffers in `FelixHipWorkspace` / `FftPlanCache` across frames.

## Precision Parity (`PrecisionMode`)
- [x] **Full CPU `PrecisionMode` support**: Replaced compile-time `buildconfig.F` with runtime `conf.precision_mode` dispatch (`correlate2dTyped(InterpF, SolverF, ...)` and `fftIsF32()`), supporting `.pure_f32`, `.pure_f64`, `.hybrid_fft_f32`, and `.hybrid_solv_mixed` on CPU and verified in `test_parity.zig`.
