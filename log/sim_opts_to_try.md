# Portable SIMD Optimisation Plan for Felix (`@Vector`)

## 1. Architecture & Build-Time Configuration (Riley Pattern)

Before implementing any SIMD kernel, we will mirror `riley-raster`'s module and build-option architecture:

- **`src/felix/zig/buildoptions.zig`**:
  - `SimdMode = enum { off, on }` (default `.on`, selectable via `-Dsimd=on|off`)
  - `simd_vector_width: u32 = 0` (0 → default `S = 8` for `f64`, targeting 512-bit logical vectors so LLVM lowers cleanly to AVX-512 or 2× AVX2)
  - Per-kernel A/B strategy enums (e.g. `InterpSimdMode`, `OptSimdMode`, `FilterSimdMode`, `StrainSimdMode`) exposed as `zig build` options so every candidate (`scalar`, `inner`, `outer`, `hybrid`, gather variants) can be A/B benchmarked and parity-tested from the same codebase.
- **`src/felix/zig/buildconfig.zig`**:
  - `F = f64`, `S = SimdWidth` (default `8` for `f64`), `VecSF = @Vector(S, F)`, `VecSU = @Vector(S, usize)`, `VecSI = @Vector(S, isize)`, `VecSI32 = @Vector(S, i32)`, `VecSB = @Vector(S, bool)`, `VecSU8 = @Vector(S, u8)`.
- **File split convention** (applied incrementally per subsystem as we optimise it):
  - `FILE.zig`: thin wrapper / public import point dispatching via `comptime buildconfig`.
  - `FILE_common.zig`: shared types and helpers (when needed).
  - `FILE_scalar.zig`: existing scalar implementation (always preserved and verified under `-Dsimd=off`).
  - `FILE_simd.zig`: portable `@Vector` implementation(s).
- **Acceptance workflow**:
  - Every item below is implemented in its own step, verified against `test-unit`, `test-parity`, `test-strain`, and `test-stereo` in `ReleaseSafe` (both `-Dsimd=off` and `-Dsimd=on`), benchmarked in `ReleaseFast` (`T = 1, 4, 8`), and logged in `./log/simd_perf_log.md` with an explicit **Accept / Reject** decision.

---

## 2. Numbered List of SIMD Opportunities to Investigate

### 1. Bicubic B-Spline & Hermite Interpolation (`interp.zig`) — **Highest Impact**
Called on every pixel of every subset on every `ICGN` / `FALM` iteration (both reference gradients and deformed image sampling), plus every FFT window fill and stereo epipolar strip.
- **Outer SIMD (over `S` pixels)**:
  - Evaluate `S` warped `(x_def, y_def)` coordinates simultaneously: compute `VecSI` floor indices, `VecSF` fractional parts `(dx, dy)`, and `4×` cubic B-spline basis weights `wx[0..4]`, `wy[0..4]` in `VecSF`.
  - **Gather strategies to A/B test**:
    1. *Scalar-loop gather into `[16]VecSF`*: pack the `4×4` coefficient neighbourhood for each of the `S` lanes, then run the 16-FMA tensor contraction in `VecSF`.
    2. *Row-contiguous load + shuffle* (when `S` pixels are adjacent along `x` with near-unit stride, e.g. `RIGID` or small-strain `AFFINE` rows): load contiguous `4`-wide or `S+3`-wide slices from `coeffs[row]` when integer `ix` is monotonic, falling back to scalar gather when warped coordinates jump.
- **Inner SIMD (within 1 pixel's `4×4` stencil)**:
  - Each pixel's `4×4` stencil has 4 contiguous `f64`s per row (`@Vector(4, f64)`). Load 4 rows as `4 × @Vector(4, f64)`, compute `wx` as `@Vector(4, f64)`, do 4 vector FMAs (`row0*wy[0] + row1*wy[1] + ...`), then horizontal `@reduce(.Add, acc * wx)`.
  - Zero gather overhead; naturally fits AVX2 (`256-bit = 4×f64`) and requires no coordinate packing!
- **Hybrid**:
  - Use **inner `@Vector(4, f64)`** for `evalAndDerivs` (where 3 dot products share the same 4 row loads) and compare against **outer `VecSF` (`S=8`)** across `S` pixels in the subset loop.

### 2. `ICGN` & `FALM` Inner Subset Pixel Loops (`optimizer.zig`) — **Highest Impact**
Inside `solveIcgnShape` and `solveFalmShape`, every iteration sweeps `num_px = ss_size * ss_size` (e.g. `289` for `17×17` or `961` for `31×31`) pixels: warp `(x, y) → (x_def, y_def)`, interpolate `g`, accumulate `g_sum`, `g_sq_sum` (for `ZNSSD`/`NSSD`), compute residuals `r = f_norm - g_norm`, and accumulate the `N`-element gradient (`N ∈ {2, 6, 12}`) or `N×N` Hessian.
- **Outer SIMD (over `S` pixels within a subset)**:
  - Process `S = 8` pixels per iteration of the `num_px` loop (with scalar tail for `num_px % S`).
  - Vectorise:
    - Shape-function warp `getPixel` (`AFFINE`: 4 FMAs in `VecSF`; `QUAD`: 10 FMAs in `VecSF`).
    - Deformed intensity sampling (paired with #1 outer or inner-per-lane interp).
    - Mean/variance (`ZNSSD` / `NSSD`) and `SSD` residual accumulation in `VecSF` with a single `@reduce(.Add, ...)` at the end of the subset.
    - Gradient accumulation (`grad_vec[k] += resid_v * sd_v[k]` for `k in 0..N`) using SoA `steepest_descent` layout (`[N][]f64` instead of AoS `[]f64` strided by `N`!).
- **Data layout prerequisite**:
  - Convert `steepest_descent` and `ref_subset` coordinates (`x`, `y`, `vals`, `dx`, `dy`) to **SoA** (already mostly SoA in `Subset`!) so `S` contiguous pixels load as aligned `VecSF` without gather.
- **Outer SIMD over `S` subsets** (alternative to investigate):
  - Less attractive for `RG` (reliability-guided) because subsets pop dynamically from a priority queue and converge in different iteration counts (lane divergence), whereas **over `S` pixels within one subset** has zero divergence and works identically for `RASTER`, `MULTIWINDOW`, `SINGLEWINDOW_RG`, and `MULTIWINDOW_RG`.

### 3. `ICGN` Reference Hessian & Steepest-Descent Precomputation (`optimizer.zig`)
Computed once per subset before the `ICGN` loop: evaluates `df/dp` (`N` components per pixel) and accumulates the upper triangle of the `N×N` symmetric Hessian (`N*(N+1)/2` entries: 3 for `RIGID`, 21 for `AFFINE`, 78 for `QUAD`).
- **Outer SIMD (over `S` pixels)**:
  - Compute `N` steepest-descent `VecSF` lanes simultaneously from `dx_v, dy_v, x_v, y_v` and accumulate `hess_vec[r][c] += sd_v[r] * sd_v[c]` in `VecSF`, reducing once after the pixel loop.
  - Particularly strong for `QUAD` (`N=12`, 78 Hessian entries) and `AFFINE` (`N=6`, 21 entries).

### 4. Image Prefiltering — Gaussian Filter & B-Spline Prefilter (`image.zig`, `interp.zig`)
Executed once per frame on full images (e.g. `4000×501`, `1040×1540`, `2448×2048`), which is a noticeable fraction of `ex04` and `ex09` wall time.
- **Gaussian separable convolution (`applyGaussianFilter`)**:
  - **Horizontal pass**: Outer SIMD over `S` adjacent `x` pixels (contiguous `VecSF` loads shifted by `k`), or inner SIMD over kernel taps.
  - **Vertical pass**: Outer SIMD over `S` adjacent `x` pixels along each row (`y` outer, `x` inner in steps of `S`) — 100% contiguous loads/stores, zero gathers!
- **B-spline recursive IIR prefilter (`Bspline.prefilterX` / `prefilterY`)**:
  - **`prefilterY`** (already tiled over column blocks!): Outer SIMD over `S` adjacent columns (`x .. x + S`) in the causal (`y = 1..H-1`) and anti-causal (`y = H-2..0`) sweeps — 100% contiguous `VecSF` FMAs (`row[y] = row[y] + z1 * row[y-1]`), zero dependencies across `x`!
  - **`prefilterX`**: Outer SIMD over `S` rows (`y .. y + S`) simultaneously (or transpose-block + SIMD), since each row's IIR recurrence is independent.

### 5. FFT Cross-Correlation Window Prep & Peak Search (`fourier.zig`)
Called for every multiwindow pyramid level and every stereo epipolar seed.
- **`zeroNormRefCentered` / `zeroNormDefFull`**:
  - Outer SIMD over `S` contiguous pixels for mean, variance, and `(val - mean) / std` normalisation.
- **Cross-correlation spectrum multiply (`conj(F_ref) * F_def`)**:
  - Outer SIMD over `S` complex frequency bins (`re`, `im` pairs) in `f32` or `f64`.
- **Peak `argmax` over correlation surface**:
  - Outer SIMD tracking `max_val: VecSF` and `max_idx: VecSU` over contiguous rows, then single lane reduction.

### 6. 2D/3D Strain — Local Polynomial Smoothing & Window Assembly (`smooth.zig`, `strain.zig`)
In `strain.zig`, each valid window gathers `window_size × window_size` (e.g. `5×5 = 25` or `9×9 = 81`) neighbours, builds the `M × P` design matrix (`P = 4` for `Q4`, `P = 9` for `Q9`), and solves the least-squares fit (`solveLeastSquaresColPivQR`), then computes `F`, strain tensor `E`, and principal strains.
- **Inner SIMD (within a window's QR / normal equations)**:
  - Vectorise the Householder dot products and rank-1 updates over `M` rows (`25` or `81` rows) in `VecSF`, or evaluate the `Q4`/`Q9` basis terms across `S` window points simultaneously.
- **Outer SIMD (over `S` adjacent strain windows)**:
  - For interior windows where `partial_window == 1.0` and all `window_size^2` neighbours are valid (the common fast path), `S` adjacent windows share the **exact same relative `(dx, dy)` stencil**!
  - In 2D regular grids, `Q4`/`Q9` on full interior windows has a **constant design matrix `A`** — we can pre-factor `pinv = (A^T A)^-1 A^T` once per frame (or per grid) and apply it to `S` windows at once using `VecSF`! (Note: check exact numerical parity vs per-window QR first.)
  - For 3D surfaces (where each window's local PCA tangent plane differs), **inner SIMD** over the `M` points for PCA covariance accumulation (`3×3` symmetric) and basis projection is the cleanest fit.

### 7. 3D Stereo Triangulation (`stereo.zig` — `pixelToWorld` & `undistortPoint`)
Runs across all subsets per frame (`13,343` in `ex09`, `579,520` in `ex10`).
- **Outer SIMD (over `S` subsets)**:
  - `undistortPoint` (fixed-iteration Newton/iterative lens undistortion for `k1, k2, p1, p2, k3`) vectorises cleanly across `S` subsets in `VecSF` with a lane convergence mask `VecSB`.
  - DLT `4×4` matrix assembly and `A^T A` formation can be done in `VecSF`, though `ex09`/`ex10` profiling should first confirm whether `pixelToWorld` is a significant fraction of stereo runtime compared to `ICGN` + `Bspline` (#1 and #2).

---

## 3. Recommended Implementation Order

1. **Infrastructure**: Add `buildoptions.zig`, `buildconfig.zig` (`S`, `VecSF`, `VecSU`, `VecSI`, `VecSB`, `VecSU8`), and wire `-Dsimd=on|off` + `-Dsimd-vector-width` in `build.zig`. Create `./log/simd_perf_log.md` with scalar baselines (`-Dsimd=off`).
2. **#4 `Bspline.prefilterY` + `applyGaussianFilter`** — simplest 100% contiguous outer SIMD win, great smoke test for the `FILE` / `FILE_scalar` / `FILE_simd` pattern.
3. **#1 `interp.zig` (`Bspline` `eval` & `evalAndDerivs`)** — A/B test **inner `@Vector(4, f64)`** vs **outer `VecSF` (`S=8`)** with scalar-gather vs row-contiguous load.
4. **#2 + #3 `optimizer.zig` (`ICGN` & `FALM` pixel loops + Hessian precompute)** — outer `VecSF` over `S` pixels with SoA steepest-descent layout, paired with the winning #1 interpolation mode.
5. **#5 `fourier.zig`** — SIMD normalisation, complex multiply, and peak search.
6. **#6 `strain.zig` / `smooth.zig`** — A/B test inner SIMD vs outer SIMD on full interior windows.
7. **#7 `stereo.zig`** — profile first; vectorise `undistortPoint` / triangulation if >2% of stereo wall time.
