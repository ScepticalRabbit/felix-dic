# Felix DIC — GPU (HIP) Port TODO & Unported Features

This log tracks features from CPU Felix that have **not yet** been ported to the HIP GPU backend (`.raster_gpu` and `.raster_repair_gpu`).

## Image Preparation & Filtering
- [ ] **GPU Gaussian pre-filtering** (`image_filter_kernel > 1`): Currently executed on the host before uploading the filtered image to VRAM. Move separable horizontal + vertical Gaussian blur on-device so raw images can be uploaded once.
- [ ] **Hermite cubic interpolation** (`InterpRoutine.hermite`): Only cubic B-spline (`InterpRoutine.bspline`) is implemented on GPU.

## Correlation Criteria, Shape Functions & Optimizers
- [ ] **SSD and NSSD criteria** (`CorrCrit.ssd`, `CorrCrit.nssd`): Initial GPU kernels target `CorrCrit.znssd` (DIC Challenge default).
- [ ] **Rigid and quadratic shape functions** (`ShapeFunc.rigid`, `ShapeFunc.quad`): Initial GPU kernels target `ShapeFunc.affine` (6 parameters).
- [ ] **FALM optimizer** (`OptimizerKind.falm`): Only IC-GN (`OptimizerKind.icgn`) is implemented on GPU.

## Seeding, Strategies & Workflows
- [ ] **Single-window FFT seeding** (`SeedStrategy.fft_single_win`): Initial GPU backend targets `SeedStrategy.fft_multi_win`.
- [ ] **Incremental reference image updates** (`IncrementalCond != .off`): Not yet supported on GPU.
- [ ] **3D Stereo DIC on GPU**: Initial scope is 2D DIC only.
- [ ] **Mixed-precision GPU mode** (e.g. `f32` image/interpolation with `f64` Hessian/accumulation): Deferred until pure `f32` and pure `f64` parity are established.
- [ ] **Multi-frame persistent VRAM context**: Cache `hipfftHandle` plans and device buffers across frames in multi-frame sequences.

## Precision Parity (`buildconfig.F`)
- [ ] **Full CPU `buildconfig.F` conversion**: CPU `Bspline`, `Optimizer`, `Subset`, `MultiwindowPyramid`, and `ResultArrays` currently use `f64` directly in several modules rather than `buildconfig.F`. Convert remaining CPU paths to `buildconfig.F` as needed for full pure-`f32` CPU vs pure-`f32` GPU comparison.
