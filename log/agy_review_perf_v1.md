# Felix DIC Engine — Performance Review & A/B Test Backlog

Reviewed against the **CAVL Performance Oriented Software Guide** (`performance_oriented_software_guide.md`).

---

## Executive Summary

Felix already exhibits several strong performance-oriented foundations:
- **Explicit memory and concurrency primitives:** explicit `std.mem.Allocator` / `std.Io` passing, zero-oversubscription `ManagedThreadPool`, and `ParaChunkExecutor` (`parachunkexec.zig`, `scalingpolicy.zig`).
- **Stack-allocated small linear algebra:** `lagomath` `Mat(N, N, f64)` / `Vec(N, f64)` with Cholesky/LU factorization cached once per subset in IC-GN (`optimizer.zig`).
- **Row-major B-spline Y-prefiltering:** `Bspline.prefilterY` (`interp.zig:145-182`) already traverses rows in the outer loop to preserve cache locality.
- **SoA result storage:** `ResultArrays` and `DicResults` (`results.zig`) store output fields in contiguous parallel slices.

However, several high-leverage bottlenecks remain in the hottest paths—particularly for dense grids (`ex04_dic_challenge`: 4000×501, `step=1`, ~1.9M subsets) and multi-frame runs (`ex02_plate_with_hole`: 1040×1540, 11 frames). The numbered list below provides **16 concrete, A/B-testable suggestions** ordered roughly by expected impact.

---

## Tier 1 — High Impact (Hot Path: Solver, Interpolation, RG Threading, FFT)

### 1. Eliminate Redundant Deformed-Subset Re-evaluation in IC-GN (and Redundant Final ZNCC)
- **Guide Principles:** §2 (Design for Performance), §3 (Reuse hot data / avoid redundant work).
- **Location:** `src/felix/zig/optimizer.zig:388-535` (`solveIcgnShape`, `evalIcgnCost`).
- **Current Behaviour:**
  - At the start of every `while` iteration, `solveIcgnShape` calls `evalIcgnCost(..., self.params, &mean_def, &norm_def, &cost)` to warp and interpolate all `num_px` pixels.
  - At the end of the same iteration, it calls `evalIcgnCost(..., self.trial_p, &dummy_mean, &dummy_norm, &trial_cost)` and copies `trial_p` into `params`.
  - On the next iteration, it **re-warps and re-interpolates the exact same `params`** that it just evaluated. For a 4-iteration convergence, IC-GN executes 8 full deformed-subset evaluations instead of 5 (~40–50% wasted work).
  - Additionally, if all 8 backtracks fail and `trial_p` is reverted to `params`, `ss_def.vals` still holds the rejected trial rather than `params`.
  - Finally, line 531 calls `subset_mod.zncc(ss_ref.vals, ss_def.vals)` (two extra passes over `num_px`), even though for `.znssd`, $\text{ZNCC} = 1 - \frac{1}{2}\text{cost}$.
- **Proposed Change:**
  - Evaluate `evalIcgnCost` once **before** the `while` loop to initialize `cost`, `mean_def`, `norm_def`, and `curr_def_vals`.
  - Use a double-buffered `trial_def_vals` scratch slice on `Optimizer` so accepting a trial step is a pointer/slice swap (`curr_def_vals` ↔ `trial_def_vals`) and `mean_def`/`norm_def`/`cost` are carried directly into the next iteration.
  - For `.znssd`, compute `res.cost = 1.0 - 0.5 * cost` directly (or reuse `mean_ref`/`norm_ref`/`mean_def`/`norm_def` in a single pass for `.ssd`/`.nssd`).
- **A/B Test Plan:**
  - Measure correlation time on `ex02` and `ex04` (1T and multi-thread).
  - Verify `test-unit` and `test-parity` pass with identical iteration counts and displacements within `1e-12` (and verify the rejected-backtrack edge case).

---

### 2. Precompute Reference Image Values & Gradients Once per Reference Image (and Fuse `evalAndDerivs`)
- **Guide Principles:** §3 (Memory hierarchy, avoid repeated work), §2 (Algorithmic complexity).
- **Location:** `src/felix/zig/optimizer.zig:302-308`, `src/felix/zig/scans.zig:76-77, 238-239`, `src/felix/zig/interp.zig:195-335`.
- **Current Behaviour:**
  - For every subset, `scans.zig` calls `ss_ref.fillFromCentreCoords(cx, cy, interp_ref)` (calling `interp_ref.eval`), and then `solveIcgnShape` immediately calls `interp_ref.evalDx` and `interp_ref.evalDy` at the exact same coordinates.
  - That performs **3 separate 4×4 B-spline tensor evaluations** per reference pixel per subset.
  - Worse, on dense grids (`ex04`: `subset_size=17`, `subset_step=1`), each image pixel belongs to up to `289` overlapping subsets, causing ~549M redundant B-spline evaluations of the static reference image.
  - For standard (non-incremental) DIC with odd `subset_size`, every reference subset pixel lies on an **exact integer pixel coordinate**.
- **Proposed Change:**
  - **Variant A (Integer-grid precomputation):** Precompute contiguous `ref_f`, `ref_dfdx`, and `ref_dfdy` grids once per reference image (in parallel via `exec.runStaticRange`). When a subset's `(cx - half_x, cy - half_y)` is integer-aligned, copy rows directly from these buffers instead of calling the interpolator.
  - **Variant B (Fractional fallback / incremental DIC):** Replace the 3 separate calls (`eval`, `evalDx`, `evalDy`) with a single `evalAndDerivs` pass when filling the reference subset.
- **A/B Test Plan:**
  - Compare `ex04` (high overlap, `step=1`) and `ex02` (`step=10`, 11 frames) prep time + correlation time separately.
  - Check memory footprint (`3 * W * H * 8` bytes ≈ 48 MB for 4000×501) vs correlation speedup.
  - Verify exact numerical equivalence against current `eval`/`evalDx`/`evalDy` on both integer and incremental (fractional) reference cases (`ex06`).

---

### 3. Skip (or Lazily Compute) Unused Finest-Level FFTs in `multiwindow_rg`
- **Guide Principles:** §2 (Algorithmic complexity / avoid unnecessary work), §3 (Working set & memory traffic).
- **Location:** `src/felix/zig/scans.zig:242-258, 520-544`, `src/felix/zig/multiwindow.zig:574-635`.
- **Current Behaviour:**
  - In `runMultiwindowRg`, `pyramid.calcRigidDisplacements` runs full 2D FFT cross-correlation on **all** pyramid levels—including the finest level (`subset_size`, `subset_step`).
  - For `ex04` (`step=1`, `size=17`), this runs ~1.9M `17×17` FFT correlations (each doing 3 2D FFTs!).
  - Yet in `rgWorkerTask` (`scans.zig:242-258`), `fft_u`/`fft_v` at the finest level are **only read** for the seed point(s) and as a fallback when `results_def.valid_match[current.idx]` is `false`. For well-correlated images, >99% of finest-level FFT results are computed and immediately discarded.
- **Proposed Change:**
  - In `runMultiwindowRg`, stop eager pyramid FFT calculation at level `num_levels - 2` (the coarsest-to-penultimate levels) and compute finest-level FFT **lazily on demand** (only for seeds and when a worker hits the `!valid_match` fallback branch, using a per-worker `FftWorkspace` and interpolating from the penultimate level).
- **A/B Test Plan:**
  - Benchmark `ex04` and `ex02` end-to-end and FFT-phase timings.
  - Verify 100% identical outputs on `test-parity`, `ex02`, `ex04`, `ex06`, and `ex11_crack_detection` (which exercises failed/discontinuous subsets where the fallback triggers).

---

### 4. SIMD-Vectorise `Bspline.eval` / `evalAndDerivs` with Vertical Accumulation + Unchecked Interior Path
- **Guide Principles:** §5 (SIMD — avoid unnecessary horizontal reductions), §7 (Validate once upstream, assert invariants in hot kernels).
- **Location:** `src/felix/zig/interp.zig:89-108, 195-335`.
- **Current Behaviour:**
  - `Bspline.eval` and `evalAndDerivs` are purely scalar, perform 4 separate row dot products, convert `self.px_hori - 1` / `self.px_vert - 1` to `f64` on every call, and run `std.math.clamp` on every pixel.
- **Proposed Change:**
  - Pre-store `max_x_f: f64` and `max_y_f: f64` on `Bspline`.
  - Load each of the 4 rows as `@Vector(4, f64)` and accumulate **vertically** across `by`:
    `acc = r0 * @splat(by[0]) + r1 * @splat(by[1]) + r2 * @splat(by[2]) + r3 * @splat(by[3])`,
    then perform a **single** horizontal `@reduce(.Add, acc * bx)`. (For `evalAndDerivs`, `dfdx` reuses `acc` with `dbx`, and `dfdy` accumulates vertically with `dby` then dots with `bx`—only 3 horizontal reductions total instead of 8+.)
  - Add `evalUnchecked` (with `std.debug.assert` bounds checks) for affine/rigid subsets whose 4 warped corners are validated to lie strictly inside `[0, max_x] × [0, max_y]`.
- **A/B Test Plan:**
  - Micro-benchmark `Bspline.eval` and `evalAndDerivs`, then full `ex02`/`ex04` runs in `ReleaseFast` and `ReleaseSafe`.
  - Verify numerical equivalence within `1e-13` against the scalar reference implementation.

---

### 5. Restructure IC-GN `steepest_descent` to SoA, Hoist `ref_norm`, and SIMD-Vectorise Solver Loops
- **Guide Principles:** §3 (SoA vs AoS matched to access pattern), §5 (SIMD contiguous loads, small local accumulation).
- **Location:** `src/felix/zig/optimizer.zig:310-430, 550-590`.
- **Current Behaviour:**
  - `steepest_descent` is stored in AoS layout `[num_px * N]` (`N = 6` for affine). Accumulating `grad` and `hess` iterates over `N` inside the pixel loop, preventing contiguous SIMD dot products.
  - `(ss_ref.vals[ii] - mean_ref) * inv_norm_ref` is recomputed on **every pixel of every IC-GN iteration** and every backtrack, even though `ss_ref` is invariant during `solve`.
  - `computeSubsetStats`, `computeSubsetL2Norm`, residual/cost accumulation, and `grad` accumulation are all scalar loops.
- **Proposed Change:**
  - Store `steepest_descent` in **SoA** layout (`N` contiguous slices of length `num_px`, padded/aligned to SIMD width `V = 4` for `f64`).
  - Precompute `ref_norm[0..num_px]` once per subset in a reusable scratch buffer on `Optimizer`.
  - Vectorise `computeSubsetStats`, `evalIcgnCost` (residual + cost), `grad[j] = dot(sd[j], resid)`, and upper-triangle `hess[r][c] = dot(sd[r], sd[c])` using `@Vector(4, f64)` with scalar tail handling.
- **A/B Test Plan:**
  - A/B test SoA + hoisted `ref_norm` alone first, then add `@Vector(4, f64)` dot products.
  - Measure on `ex02` (`size=31`, `num_px=961`) and `ex04` (`size=17`, `num_px=289`) across `.rigid`, `.affine`, and `.quad`.
  - Verify parity within tolerance (floating-point reduction order changes slightly with SIMD).

---

### 6. Resolve `Interpolator` and `CorrCrit` Dispatch at Compile Time Outside Hot Pixel Loops
- **Guide Principles:** §6 (Dispatch and Specialisation — prefer compile-time dispatch over runtime switches in hot inner loops).
- **Location:** `src/felix/zig/optimizer.zig:215-260, 405-425, 550-590`, `src/felix/zig/interp.zig:595-682`, `src/felix/zig/subset.zig:166-188`.
- **Current Behaviour:**
  - `interp_def` is passed as `*const Interpolator` (tagged union `.bspline` / `.hermite`), forcing a runtime union-tag switch on **every pixel** in `evalIcgnCost`, `falmStep`, `fillFromCentreCoords`, and `singleWindowFftccPeakCentre`.
  - `self.corr_crit` is branched on inside the inner pixel loop of `solveIcgnShape` (`optimizer.zig:414-420`) and `evalIcgnCost`.
  - `Subset.fillFromShapeParams` calls `shapefunc.warpPixelRuntime`, switching on `shape_func` per pixel.
- **Proposed Change:**
  - Dispatch on `interp_def.*` (`.bspline` vs `.hermite`) and `self.corr_crit` (`.ssd`, `.nssd`, `.znssd`) **once** at the `Optimizer.solve` (or scan-loop) boundary, passing concrete `*const Bspline` / `*const Hermite` and `comptime CORR: CorrCrit` into `solveIcgnShape` / `evalIcgnCost` / `falmStep`.
  - Check code-size impact (avoid unnecessary combinatorial explosion: e.g., only specialize the inner kernel functions, not outer orchestration).
- **A/B Test Plan:**
  - Measure runtime on `ex02` and `ex04` AND binary size / compile time (per Guide §6 & §8).
  - Expect exact bitwise equivalence.

---

### 7. Eliminate Dead `ss_def.x/y` Stores, Redundant `shiftToLocalCoordinates`, and Hoist Row-Invariant Warp Math
- **Guide Principles:** §3 (Avoid moving unnecessary bytes; recomputing cheap values beats memory traffic).
- **Location:** `src/felix/zig/subset.zig:118-190`, `src/felix/zig/optimizer.zig:554-557`, `src/felix/zig/shapefunc.zig:18-45`.
- **Current Behaviour:**
  - `fillFromCentreCoords` writes global `px_x`, `px_y` into `ss_ref.x`/`ss_ref.y`, and `shiftToLocalCoordinates` immediately loops over all `num_px` elements again to subtract `cx`, `cy`—even though the local coordinates `(-half..+half)` are **identical for every subset**!
  - `evalIcgnCost` writes `ss_def.x[ii] = warped.x` and `ss_def.y[ii] = warped.y` on every iteration and backtrack, even though IC-GN **never reads `ss_def.x` or `ss_def.y`** (16 bytes/pixel of dead stores).
  - `evalIcgnCost` loops 1D over `0..num_px`, loading `ss_ref.x[ii]` and `ss_ref.y[ii]` and computing full 2D affine/rigid warp equations per pixel.
- **Proposed Change:**
  - Remove `ss_def.x`/`ss_def.y` writes from IC-GN (`Subset(f64, false)` for IC-GN).
  - Precompute the 1D local coordinate arrays `rel_x[0..size_x]` and `rel_y[0..size_y]` once per subset size (or compute on the fly).
  - Loop 2D `(yy, xx)` in `evalIcgnCost`: for `.affine` and `.rigid`, hoist the `yy`-dependent base `(row_x, row_y)` out of the inner `xx` loop so each pixel warp is just `px_x += step_xx; px_y += step_yx;` (or `row_x + step_xx * rel_x[xx]` to avoid drift).
- **A/B Test Plan:**
  - Benchmark `ex02` and `ex04` (1T and multi-thread).
  - Verify numerical equivalence (`row_x + step_xx * rel_x` matches `warpPixel` to ~`1e-14`).

---

### 8. Reduce `QueueGlobal` Mutex Contention, Fix Spin-Lock Hammering, and Mitigate False Sharing in RG Scanning
- **Guide Principles:** §5 (Multithreading — avoid mutexes in hot paths, avoid false sharing, coarse enough work units), §4 (Presized containers).
- **Location:** `src/felix/zig/rg.zig:20-127`, `src/felix/zig/scans.zig:185-265`.
- **Current Behaviour:**
  - Every RG worker acquires a single global `QueueGlobal.mutex` **twice** per popped point (`pushSlice` then `pop`), causing ~3.8M lock acquisitions on `ex04`.
  - When the heap is temporarily empty (ramp-up from seed and ramp-down at the end), idle workers spin in `while (active_threads > 0)` repeatedly locking and unlocking `self.mutex`, starving the active worker trying to push.
  - `QueueGlobal.items` starts `.empty` and dynamically reallocates under the mutex.
  - `computed_mask` (`[]std.atomic.Value(u8)`), `results_def.valid_match` (`[]bool`), and `results_def.conv` (`[]bool`) pack 64 adjacent subsets per 64-byte cache line; concurrent workers processing neighboring subsets trigger cache-line bouncing (false sharing).
- **Proposed Change:**
  - **8a (Low-risk baseline fix):** Pre-allocate `QueueGlobal.items` to `ss_grid.num`; fuse `pushSlice` + `pop` into a single `pushSliceAndPop` under one lock acquisition; replace lock-hammering spin in `pop` with a condition variable (`std.Io.Condition`) or an atomic `queue_len` check before taking the mutex.
  - **8b (High-scaling architecture):** Batch/local priority queues—each worker maintains a small thread-local heap (e.g., popping/pushing batches of `K = 4..16` points or spilling to the global queue only when local size exceeds a threshold), cutting global mutex traffic by an order of magnitude.
- **A/B Test Plan:**
  - Measure multi-thread scaling (`1, 2, 4, 8, 16` threads) on `ex04` and `ex02`.
  - Note: RG traversal order is already nondeterministic across threads; verify that convergence rate, valid subset count, and displacement accuracy remain within parity tolerances.

---

### 9. Cache PocketFFT Plans per Worker/Level and Streamline `fourier.zig` Normalization & Peak Fit
- **Guide Principles:** §4 (No allocation in hot loops), §3 (Fewer memory passes), §5 (SIMD).
- **Location:** `src/felix/c/pocketfft_wrapper.cpp:10-96`, `src/felix/zig/fourier.zig:180-494`.
- **Current Behaviour:**
  - Every `felix_r2c_2d_*` and `felix_c2r_2d_*` call invokes `pocketfft::r2c`/`c2r`, which internally constructs 1D FFT plans (allocating C++ `std::vector` twiddle tables and scratch buffers) **3 times per subset**.
  - `singleWindowFftccPeakCentre` recomputes `@round(win_origin_x + cc)` inside the inner pixel loop and executes **4 separate passes** over `ss_ref.vals` and `ss_def.vals` (fill + mean + variance + normalize).
  - `QuadFitSolver.solvePeakOffset` runs a 6×6 LU solve and a 2×2 LU solve per peak, even though the 3×3 neighborhood `{-1,0,1}²` has a fixed analytical closed-form least-squares solution.
  - The complex conjugate multiply in `correlate()` (`fourier.zig:218-226`) is scalar.
- **Proposed Change:**
  - Expose an opaque reusable `FelixFftPlan2d` in `pocketfft_wrapper.cpp` (created once per worker/level in `FftWorkspace.init`) that precomputes the row/col PocketFFT plans and reuses a scratch buffer with zero per-call heap allocations.
  - Hoist `target_x`/`target_y` integer offsets out of the `singleWindowFftccPeakCentre` loop, fuse mean accumulation into the fill pass (reducing 4 passes to 3 or 2), and SIMD-vectorise the complex multiply in `correlate()`.
  - Replace the 6×6 + 2×2 LU solves in `QuadFitSolver` with the exact closed-form 3×3 quadratic coefficients + 2×2 Cramer's rule.
- **A/B Test Plan:**
  - Benchmark `runMultiwindowOnly` and `multiwindow_rg` FFT phases on `ex02` and `ex04` (both `f32` and `f64` FFT precision).
  - Verify peak offsets match to `< 1e-12` (f64) / `< 1e-6` (f32).

---

## Tier 2 — Medium Impact (Preparation, Grid Setup, Cache Locality, Reuse)

### 10. Replace $O(W \cdot H \cdot S^2)$ ROI Validation in `subset.createGrid` with an $O(1)$ 2D Integral Image
- **Guide Principles:** §2 (Algorithmic complexity), §3 (Predictable linear traversal).
- **Location:** `src/felix/zig/subset.zig:203-250`.
- **Current Behaviour:**
  - For every candidate subset, `createGrid` loops over all `size_x * size_y` mask pixels. On `ex04` (`step=1`, `size=17`), this performs up to ~550M boolean reads on a single thread.
  - Also allocates a temporary `valid_grid: []u8` that is redundant once `mask` is populated directly.
- **Proposed Change:**
  - Build a `(height + 1) × (width + 1)` `u32` 2D prefix-sum table of `img_roi` in a single linear pass ($O(W \cdot H)$).
  - Query `valid_count` for each candidate subset in **O(1)** (4 integer adds/subs), and populate `mask` directly without `valid_grid`.
- **A/B Test Plan:**
  - Measure `createGrid` / preparation time on `ex04` (`step=1`) and `ex02` (`step=10`).
  - Verify bitwise-identical `SubsetGrid` outputs (`num`, `mask`, `coords`, `neigh`).

---

### 11. Fix Column-Strided Cache Thrashing in `image.applyGaussianFilter` Vertical Pass and Vectorise Interior
- **Guide Principles:** §3 (Cache lines & sequential traversal), §5 (SIMD).
- **Location:** `src/felix/zig/image.zig:229-299` (`filterFloatSlice`).
- **Current Behaviour:**
  - `vertRange` loops over columns `xx` in the outer loop and rows `yy` in the inner loop, reading and writing `self.data[yy * width + xx]` with a stride of `width * sizeof(T)` (16 KB/row on `ex04`), causing severe L1/L2 cache thrashing.
  - `horizRange` clamps `std.math.clamp(xx_i + tap, 0, max_x)` on every tap of every pixel, inhibiting SIMD auto-vectorisation.
- **Proposed Change:**
  - Rewrite `vertRange` to traverse **row-major** (reading from a temporary output/double buffer or a `kernel_size`-row ring buffer per worker) with `xx` as the innermost contiguous loop, enabling full SIMD across `xx` and sequential cache-line prefetching.
  - Split `horizRange` into `[0..radius)`, interior `[radius..width-radius)` (unchecked, SIMD-friendly), and `[width-radius..width)`.
- **A/B Test Plan:**
  - Benchmark `applyGaussianFilter` standalone and `ex02` (11 frames) / `ex04` prep times at 1T and multi-thread.
  - Verify filtered pixel values match within `1e-6` (`f32`) / `1e-14` (`f64`).

---

### 12. Fuse `lambda` Scaling into `Bspline.prefilterX/Y`, Align `prefilterY` Chunks to 64 Bytes, and Hoist `PixelData` Switch
- **Guide Principles:** §3 (Memory bandwidth, avoid false sharing), §6 (Hoist runtime dispatch).
- **Location:** `src/felix/zig/interp.zig:43-185`.
- **Current Behaviour:**
  - `Bspline.init` (`CopyCtx.run`) switches on `img.data` (`getPixelF64`) and runs `std.math.clamp` on every pixel.
  - `prefilterX` and `prefilterY` each do a separate full-image pass just to multiply by `lambda` before the causal IIR pass (`curr += pole * prev`).
  - `prefilterY` splits `0..padded_hori` across workers without aligning `start_x`/`end_x` to 8-element (64-byte) boundaries, causing false sharing on boundary cache lines on every row.
- **Proposed Change:**
  - Switch on `img.data` once outside the copy loop and separate border clamping from the interior row copy.
  - Fuse `* lambda` directly into the causal pass (`row[xx] = lambda * row[xx] + pole * row[xx - 1]`), saving 2 full-image memory sweeps per image.
  - Align `prefilterY` worker column partitions to multiples of 8 `f64`s (64 bytes).
- **A/B Test Plan:**
  - Benchmark `Bspline.init` on `ex02` (11 images) and `ex04` (2 images) at 1T and multi-thread.
  - Verify `coeff_padded` matches within `1e-13`.

---

### 13. Reuse Per-Worker Scratch Buffers Across Frames, Pyramid Levels, and Retry Passes
- **Guide Principles:** §4 (Allocate scratch memory outside the hot path and reuse it).
- **Location:** `src/felix/zig/engine.zig:240-440`, `src/felix/zig/scans.zig:51-67, 199-215, 290-330`, `src/felix/zig/rg.zig:142-158, 198-201`, `src/felix/zig/multiwindow.zig:205-232`.
- **Current Behaviour:**
  - Multi-frame workloads (`ex02`: 11 frames) allocate and free `computed_mask`, `QueueGlobal`, per-worker `ss_ref`/`ss_def`/`Optimizer` (in RG and up to 3× more in `retryBadPoints`), and `workers` copies of `FftWorkspace` on **every frame and every pyramid level**.
- **Proposed Change:**
  - Introduce a `WorkerScratch` struct owned by `calculate2dCore` (one per worker, plus reusable `computed_mask`, `QueueGlobal`, and `FftWorkspace` sized to max `search_area`) and pass it into `scans` / `rg` / `multiwindow`.
- **A/B Test Plan:**
  - Measure allocation count (via a counting allocator wrapper) and total elapsed time on `ex02` (11 frames).
  - Verify zero behavior change and leak-free cleanup with `std.testing.allocator`.

---

### 14. Eliminate Redundant Frame-0 TIFF Decode, Intermediate Image Clones, and Incremental Ref Reload
- **Guide Principles:** §3 (Avoid unnecessary copies), §4 (Ownership), §2 (Avoid redundant I/O).
- **Location:** `src/felix/zig/engine.zig:60-95, 162-186, 281, 336, 377`.
- **Current Behaviour:**
  - `calculate2dFiles` reads and decodes the entire frame-0 TIFF just to inspect `width` and `height`, frees it, and then `calculate2dCore` decodes frame 0 a **second time**.
  - `buildInterpolatorFromImage` clones the input `Image`, then `applyGaussianFilter` allocates a new `f32` buffer and frees the clone, then `Bspline.init` allocates `f64` and copies again.
  - In incremental DIC (`ex06`), when `shouldUpdateRef` triggers, `engine.zig` frees `interp_ref_l` and calls `source.loadInterp(..., img_num - 1, conf)`—re-reading from disk, re-filtering, and re-prefiltering the exact frame that was just held in `interp_def_l` on the previous iteration.
- **Proposed Change:**
  - Add a lightweight `image.readTiffDimensions(allocator, path)` (or pass the already-loaded `ref_img` into `calculate2dCore`).
  - Keep the previous `interp_def_l` alive across loop iterations when `conf.incremental_cond != .off` so reference updates are a zero-cost move (`interp_ref_l = prev_interp_def_l`).
  - Allow `applyGaussianFilter` to output directly into a caller-supplied/new `f32` buffer from a `const Image` without an intermediate `img.clone`.
- **A/B Test Plan:**
  - Benchmark `ex02`, `ex04`, and `ex06_incremental` end-to-end.
  - Verify exact numerical equivalence.

---

## Tier 3 — Targeted / Secondary Paths (Outlier Filter, FA-LM, Hermite, CSV I/O)

### 15. Precompute Lookup Tables & Parallelise `removeOutliersVector`; Use Top-4 Selection in `buildSeedMap`
- **Guide Principles:** §3 (Avoid redundant transcendentals), §5 (Multithreading), §2 (Algorithmic complexity).
- **Location:** `src/felix/zig/multiwindow.zig:111-167, 332-446`.
- **Current Behaviour:**
  - `removeOutliersVector` runs single-threaded and recomputes `@exp(-(dx²+dy²)/(2r²))` and `pow(log1p(peak)/log_max, corr_power)` for every neighbor of every subset (up to 48× redundant `exp`/`log1p`/`pow` calls per subset).
  - `buildSeedMap` allocates a dynamic `ArrayList` and runs a full `std.mem.sort` over up to 121 candidates just to take the 4 closest.
- **Proposed Change:**
  - Precompute the `(2r+1)×(2r+1)` spatial weight table and an `O(N)` `corr_weight[0..num]` array once, then parallelise the subset loop via `exec.runStaticRange`.
  - Replace the `ArrayList` + sort in `buildSeedMap` with a stack-allocated 4-element insertion buffer (`[4]DistCandidate`).
- **A/B Test Plan:**
  - Benchmark multi-window pyramid build and outlier filter stages on `ex02` and `ex04`.
  - Verify exact numerical equivalence.

---

### 16. Secondary-Path Cleanups: Hoist `falmStep` Ref Stats, Parallelise `Hermite.init`, and Buffer CSV Output
- **Guide Principles:** §4 (No per-row/per-iteration allocations or redundant work), §3 (Sequential traversal), §5 (Multithreading).
- **Location:** `src/felix/zig/optimizer.zig:698-770`, `src/felix/zig/interp.zig:340-415`, `src/felix/zig/results.zig:191-235`.
- **Current Behaviour:**
  - `falmStep` recomputes `mean_ref`, `sum_sq_ref`, and `inv_norm_ref` on every FA-LM iteration even though `ss_ref` is constant across the solve.
  - `Hermite.init` is single-threaded and performs strided column reads/writes for `dy`.
  - `ResultArrays.writeToDisk2d` calls `std.fmt.allocPrint` (1 heap allocation + free) **per CSV row** (~1.9M allocations on `ex04`).
- **Proposed Change:**
  - Compute `mean_ref`/`inv_norm_ref` once in `solveFalmShape` before the iteration loop.
  - Parallelise `Hermite.init` row/column passes via `exec` and use tiled/transposed traversal for `dy`.
  - Pre-size `out_buf` in `writeToDisk2d` and format rows directly via `out_buf.writer(allocator)` (or buffered I/O) with zero per-row heap allocations.
- **A/B Test Plan:**
  - Test FA-LM workloads, Hermite interpolation workloads, and CSV-output runs separately.
  - Verify byte-identical CSV output and parity-equivalent FA-LM / Hermite results.

---

## Recommended A/B Testing Protocol

To keep each optimisation cleanly measurable (per Guide §1 and §8):
1. **Correctness gate first:** Run `zig build test-unit` and `zig build test-parity` in `Debug` and `ReleaseSafe` after every change.
2. **Representative workloads:** Benchmark in `ReleaseFast` on both `bench_ex02_plate_with_hole` (multi-frame, larger `31×31` subsets, `step=10`) and `bench_ex04_dic_challenge` (single-frame, dense `17×17` subsets, `step=1`, ~1.9M subsets) at `1` thread and max physical cores.
3. **Separate phase timings:** Add optional phase instrumentation (image load/filter, B-spline prefilter, grid/pyramid build, FFT pre-alignment, RG/IC-GN solve, retry) so improvements in one stage are not masked by another.
4. **Suggested execution order:** Start with **#1** (IC-GN double-eval), **#3** (lazy finest-level FFT in `multiwindow_rg`), and **#2** (precomputed ref gradients)—these three alone address the largest algorithmic waste before introducing SIMD (**#4**, **#5**) and RG queue redesign (**#8**).
