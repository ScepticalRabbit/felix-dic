# Why Felix (Zig) Is Faster Than `pyvale` (C++) — First-Pass Analysis

## Reference Context

- **Felix revision**: `v2026.12.0` (`zig 0.17.1`, `-Doptimize=ReleaseFast`, `f64`, no explicit `@Vector` SIMD in DIC kernels yet)
- **`pyvale` reference commit**: `679ec2db46ba2f65b313ae511eddb00cf9892bca`
- **`lagomath` commit**: `e05250cbfc12723aff620ff58dcc9098288e7955`
- **Workload**: `ICGN` + `AFFINE` + `ZNSSD` + `MULTIWINDOW_RG` + `BSPLINE` + Gaussian prefilter (`5x5, sigma=1.0`), median of 3 runs after 1 warmup, end-to-end (including TIFF loading and image prefiltering).

| Benchmark | Threads | `pyvale` C++ (ms) | `felix` Zig (ms) | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| `ex04_dic_challenge` (1 frame, 4000×501, 3,884 subsets) | 1 | 410.85 | 298.86 | **1.37x** |
| `ex04_dic_challenge` (1 frame, 4000×501, 3,884 subsets) | 4 | 284.06 | 195.88 | **1.45x** |
| `ex04_dic_challenge` (1 frame, 4000×501, 3,884 subsets) | 8 | 270.38 | 177.77 | **1.52x** |
| `ex02_plate_with_hole` (11 frames, 13,343 subsets/frame) | 1 | 30,809.66 | 23,009.14 | **1.34x** |
| `ex02_plate_with_hole` (11 frames, 13,343 subsets/frame) | 4 | 7,862.20 | 6,089.72 | **1.29x** |
| `ex02_plate_with_hole` (11 frames, 13,343 subsets/frame) | 8 | 4,147.44 | 3,278.34 | **1.27x** |

*Note: These are end-to-end timings; per-phase profiling (TIFF I/O vs. Gaussian/B-spline prefilter vs. FFTCC vs. ICGN/RG) has not yet been broken out separately.*

---

## Why Felix Is Faster on the First Pass

1. **No virtual dispatch on `Interpolator::eval` (`eval`, `eval_dx`, `eval_dy`, `eval_and_derivs`)**
   - In `pyvale`, `Interpolator` is an abstract base class with `virtual` methods. Every pixel sample inside every subset, every ICGN iteration, every backtracking trial, and every FFT window fill goes through an indirect vtable call, blocking inlining and auto-vectorization.
   - In Felix, `Interpolator` is a closed `union(enum)` (`bspline` / `hermite`) with `inline` evaluation methods, so LLVM inlines the bicubic B-spline directly into the inner pixel loop.

2. **Compile-time shape specialization and allocation-free ICGN iterations**
   - In `pyvale`, `OptimizerBase` dispatches `get_pixel`, `get_dfdp`, and `compose_inverse` via runtime function pointers (`PixelFn`, `JacobianFn`, `ComposeInverseFn`) on every pixel. Inside `OptimizerICGN::solve`, each iteration allocates `std::vector<double> gradient(num_params, 0.0)` and `calculate_trial_cost` copies `const std::vector<double> saved = p` on the heap.
   - In Felix, `solveIcgnShape(comptime SHAPE, ...)` specializes `N` (`2`, `6`, `12`) at compile time. All shape warps, Jacobians, Hessian matrices, gradient vectors, and parameter updates live on the stack/registers with zero heap allocations inside `solve()`.

3. **Cholesky factorization instead of Gauss-Jordan matrix inversion**
   - In `pyvale`, `OptimizerICGN::precompute_hessian` constructs an `N × 2N` augmented matrix in a `std::vector<double>` and performs full Gauss-Jordan elimination to materialize `invH`.
   - In Felix, the symmetric positive-definite `N × N` Hessian is factored once per subset on the stack using `lagomath.linsolve.factorCholeskyStack` (roughly half the flops of Gauss-Jordan, with LU fallback), followed by triangular forward/back solves per iteration.

4. **Pre-factored 9×6 FFT subpixel peak fitting**
   - In `pyvale`, `FFTImpl::get_peak` runs a dynamic `Eigen::MatrixXd(9, 6).colPivHouseholderQr().solve(b)` and a `2×2` LDLT solve on every FFT window.
   - Because the 3×3 neighborhood design matrix (`dx, dy ∈ {-1, 0, 1}`) is constant, Felix pre-factors `A^T A` once in `QuadFitSolver` using Lagomath and solves each peak on the stack with zero dynamic allocations.

5. **Cache-friendly data layouts and lower-overhead concurrency**
   - **Flat neighbor lists**: `SubsetGrid.neigh` is a contiguous `[][4]i32` + `[]u8` instead of `std::vector<std::vector<int>>`, eliminating pointer chasing across tens of thousands of tiny heap allocations.
   - **Cache-blocked vertical B-spline prefilter**: `Bspline.prefilterY` sweeps row-major across column blocks (`for (1..height) |yy| for (start_x..end_x) |xx|`), keeping L1/L2 cache lines hot instead of striding vertically by full image width on every pixel.
   - **Worker pool and RG queue**: `ManagedThreadPool` + `ParaChunkExecutor` (`std.Io.Threaded`) reuses one worker pool with zero oversubscription, and `QueueGlobal` uses `spinLoopHint()` instead of `std::this_thread::sleep_for(1ms)` when RG workers briefly wait for neighbors.

---

## How `pyvale` C++ Could Be Improved to Match (or Exceed) These Speeds

None of the changes below alter the numerical contract, tolerances, or public Python API:

1. **Devirtualize `Interpolator` in hot kernels (highest impact)**
   - Template `OptimizerICGN`, `OptimizerFALM`, `Subset::fill_*`, and `get_single_window_fftcc_peak_centre` on the concrete interpolator type (`Bspline` vs. `Hermite`), dispatching once at the frame/scan boundary instead of per pixel.
   - Mark `Bspline::eval`, `eval_dx`, `eval_dy`, and `eval_and_derivs` `inline` in `dicinterpBspline.hpp` so the compiler can inline them across translation units (or enable LTO).

2. **Template optimizers on `ShapeFunc` (and `CorrCrit`) with fixed-size stack storage**
   - Replace the `PixelFn` / `JacobianFn` / `ComposeInverseFn` function pointers with compile-time template parameters (`Rigid`, `Affine`, `Quad`) and `std::array<double, N>` (or `Eigen::Matrix<double, N, 1>` / `Matrix<double, N, N>`).
   - Hoist `gradient` and `saved` out of `OptimizerICGN::solve` and `calculate_trial_cost` (or pass `trial` directly to `calculate_current_cost` without copying `p`) to eliminate all per-iteration heap allocations.

3. **Replace Gauss-Jordan `invert_matrix` with fixed-size Cholesky (`Eigen::LLT`)**
   - For `N ∈ {2, 6, 12}`, use `Eigen::Matrix<double, N, N>` with `llt()` (falling back to `partialPivLu()` if not SPD) instead of building an `N × 2N` augmented `std::vector<double>`.

4. **Precompute the 6×9 pseudoinverse for FFT subpixel peak fitting**
   - In `dicfourier.hpp`, the `9 × 6` matrix `A` is completely constant. Precompute `const Eigen::Matrix<double, 6, 9> pinv = (A.transpose() * A).inverse() * A.transpose();` once as a `static const` matrix and compute `coeffs = pinv * b` with a single tiny fixed-size matrix-vector multiply, plus a direct closed-form 2×2 solve for `H * offset = g`.

5. **Improve memory access in `Bspline::prefilter_y()` and `SubsetGrid::neigh`**
   - Tile `Bspline::prefilter_y()` over horizontal strips (e.g., 64 or 128 columns at a time) with `y` as the outer loop and `x` as the inner loop so each cache line is reused across all columns in the strip (and auto-vectorizes across `x`).
   - Replace `std::vector<std::vector<int>> neigh` in `SubsetGrid` with `std::vector<std::array<int, 4>>` + `std::vector<uint8_t> neigh_count`.

6. **Eliminate the 1 ms sleep penalty in `rg::QueueGlobal::pop`**
   - Replace `std::this_thread::sleep_for(std::chrono::milliseconds(1))` with a short spin/pause loop (`_mm_pause()` / `std::this_thread::yield()`) backed by a `std::condition_variable` so idle RG threads wake up in microseconds rather than sleeping for full millisecond quanta.

7. **Avoid per-chunk `FFTImpl` construction and enable compiler flags**
   - Ensure `pyvale`'s C++ extension is compiled with `-O3 -march=native` (or appropriate target ISA) and LTO (`-flto`) where packaging permits, and fuse `eval_dx` + `eval_dy` in `OptimizerICGN::calculate_reference_gradients` into a single `eval_and_derivs` call (cutting reference-gradient B-spline lookups in half).

---

## Phase A: 2D/3D Strain Engine (`Q4`/`Q9` Smoothing & Finite Strain)

- **Lagomath commit**: `f09fd16aa3ec21ec66ece4da71719db673afede7`
- **Workload**: `150×150` grid × 10 frames (225,000 strain windows), `window_size=5`, `partial_window=1.0`, median of 5 runs after 1 warmup.

| Case | Threads | `pyvale` C++ (ms) | `felix` Zig (ms) | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| `Q4` `ALMANSI` | 1 | 291.64 | 151.67 | **1.92x** |
| `Q4` `ALMANSI` | 4 | 86.08 | 43.01 | **2.00x** |
| `Q4` `ALMANSI` | 8 | 52.12 | 31.31 | **1.66x** |
| `Q9` `HENCKY` | 1 | 635.26 | 343.36 | **1.85x** |
| `Q9` `HENCKY` | 4 | 171.76 | 107.71 | **1.59x** |
| `Q9` `HENCKY` | 8 | 95.14 | 63.50 | **1.50x** |

### Why Felix Strain Is 1.5x–2.0x Faster

1. **Zero per-window heap allocations**:
   - In `pyvale` C++ (`strain.cpp:195`), every single window iteration constructs a fresh `Window(sw_size)` (8 `std::vector<double>` heap allocations) and calls `smooth::fit_displacements`, which allocates dynamic `Eigen::MatrixXd design(m, q)`, `displacement(m, 3)`, `scales(q)`, `ColPivHouseholderQR<MatrixXd>`, and `coefficients` on the heap — over 12 heap alloc/free pairs per window × 225,000 windows (~2.7M allocator round-trips).
   - In Felix, each worker allocates one `WorkerScratch` once before the frame loop and reuses it across all windows, calling `lagomath.linsolve.solveLeastSquaresColPivQR` in-place with zero heap allocations inside the window loop.
2. **Compile-time `Q4`/`Q9` & `StrainForm` specialization**:
   - `pyvale` dispatches `form` via `std::string` comparisons (`if (form == "GREEN") ...`) and `q` via runtime branches inside every window.
   - Felix specializes `solveFrameTyped(comptime N, comptime FORM, comptime USE_3D, ...)` so `N ∈ {4, 9}`, the QR panel width, and the strain formulation are known at compile time.
3. **Fast small-matrix Lagomath kernels**:
   - `lagomath`'s fused-panel `solveLeastSquaresColPivQR` (`N <= 10, K <= 4`), closed-form `Mat33Ops.invChecked`, closed-form `2×2` `eigenValuesSymStack`, and scaled cyclic-Jacobi `3×3` `eigenSymStack` execute entirely in registers/stack.

### How `pyvale` C++ Strain Could Be Improved

1. **Hoist `Window` and QR workspace out of the `#pragma omp for` loop**: allocate one `Window` and fixed-column `Eigen::Matrix<double, Eigen::Dynamic, Q>` / `Matrix<double, Eigen::Dynamic, 3>` per OpenMP thread inside `#pragma omp parallel` before `#pragma omp for`.
2. **Template `fit_displacements` and `engine_impl` on `Q` (`4`/`9`) and `EStrainForm` enum**: replace `std::string` comparisons and dynamic `Eigen::MatrixXd` with `Eigen::Matrix<double, Q, 3>` and `Eigen::ColPivHouseholderQR<Eigen::Matrix<double, Eigen::Dynamic, Q>>`.
3. **Use closed-form `2×2` principal eigenvalues**: for `in_plane_strain` (`2×2` symmetric), compute `0.5 * ((a + d) ± hypot(a - d, 2*b))` directly instead of invoking `SelfAdjointEigenSolver<Matrix2d>` per window.

---

## 4. Phase B — 3D Stereo DIC Engine Benchmarks

Measured on `ex09_stereo_platehole` (11 deformed stereo pairs + 1 reference pair, `1040×1540`, `subset_size=31`, `subset_step=10`, `13,343` subsets, `MULTIWINDOW_RG`, `ZNSSD`, `AFFINE`, `ICGN`, `ReleaseFast` vs `pyvale` C++, median of 3 runs):

| Threads | Felix (ms) | pyvale C++ (ms) | Speedup | Felix Scaling |
|---:|---:|---:|---:|---:|
| 1 | 42,190.67 | 53,871.06 | **1.28×** | 1.00× |
| 4 | 11,126.39 | 14,379.19 | **1.29×** | 3.79× |
| 8 | 5,924.07 | 7,727.50 | **1.30×** | 7.12× |

### Why Stereo DIC is ~1.28×–1.30× Faster

1. **Inherits all 2D DIC hot-loop gains across both cameras**: each stereo frame runs both temporal (cam0 ref → cam0 def) and stereo (cam0 ref → cam1 def) `ICGN` + `Bspline` + `MULTIWINDOW_RG` passes, where Felix's zero-allocation worker scratch, stack-based Lagomath Cholesky/LU, and `ParaChunkExecutor` dominate runtime.
2. **Stack-allocated 4×4 DLT triangulation (`pixelToWorld`)**: `stereo.zig` triangulates each subset via `lagomath.linsolve.smallestRightSingularVecStack(4, 4, f64, ...)` on stack-resident `Mat(4, 4, f64)` with static chunked parallelism across `ParaChunkExecutor`, avoiding Eigen `JacobiSVD` heap temporaries per subset.
3. **Reusable `FftWorkspace` for rectified epipolar seed correlation**: `getRigidTranslationFromRectifiedFft` uses Lagomath LU peak fitting and avoids per-call `std::vector` churn in the epipolar search strip.

