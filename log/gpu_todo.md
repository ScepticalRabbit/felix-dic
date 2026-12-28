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
- [ ] **Single-window FFT seeding** (`SeedStrategy.fft_single_win`): Initial GPU backend targets `SeedStrategy.fft_multi_win`.
- [ ] **Incremental reference image updates** (`IncrementalCond != .off`): Not yet supported on GPU.
- [ ] **3D Stereo DIC on GPU**: Initial scope is 2D DIC only.
- [x] **Mixed-precision GPU mode** (e.g. `f32` image/interpolation with `f64` Hessian/accumulation): Implemented as `PrecisionMode.hybrid_solv_mixed` and verified in `test_gpu.zig`.
- [ ] **Multi-frame persistent VRAM context**: Cache `hipfftHandle` plans and device buffers across frames in multi-frame sequences.

## Precision Parity (`buildconfig.F`)
- [ ] **Full CPU `buildconfig.F` conversion**: CPU `Bspline`, `Optimizer`, `Subset`, `MultiwindowPyramid`, and `ResultArrays` currently use `f64` directly in several modules rather than `buildconfig.F`. Convert remaining CPU paths to `buildconfig.F` as needed for full pure-`f32` CPU vs pure-`f32` GPU comparison.
