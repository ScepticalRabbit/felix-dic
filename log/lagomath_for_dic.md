# Lagomath Handoff: Primitives Needed for Felix Strain (Phase A) & Stereo DIC (Phase B)

- **Target repo**: `lagomath` (inspected at commit `e05250cbfc12723aff620ff58dcc9098288e7955`)
- **Consumer**: `felix-dic` (`v2026.12.0`, porting `pyvale` commit `679ec2db46ba2f65b313ae511eddb00cf9892bca`)
- **Design contract**: Stack-allocated fixed-size `Mat(M, N, T)` / `Vec(N, T)`, zero heap allocation in hot paths, `f64` default (generic over `T: f32 | f64`), matching `lagomath/src/linsolve.zig` conventions (comptime params first, explicit `SolveError` returns).

---

## 1. What Lagomath Already Provides (No Changes Needed)

Felix already uses (and Phase A/B will continue to use):
- `Mat(M, N, T)`, `Vec(N, T)`, `Mat33T`, `Mat33Ops`, `Vec3T`, `Vec3Ops`
- `linsolve.factorCholeskyStack` / `solveCholeskyFactoredStack` / `solveCholeskyStack` (ICGN/FALM `2×2`, `6×6`, `12×12` Hessians; `Q4`/`Q9` normal equations when well-conditioned)
- `linsolve.factorLUStack` / `solveLUFactoredStack` / `solveLUStack` (LU fallback, `3×3` camera/deformation-gradient inverses, `6×6` FFT peak fit)
- `matops.mulMatStack`, `matops.mulVecStack`

---

## 2. Missing Primitives Required for Phase A (2D & 3D Strain)

### 2.1 Small Symmetric Eigendecomposition (`N = 2`, `N = 3`, general fixed `N`)

**Where used in `pyvale` (`strain/cpp/strain.cpp`)**:
1. **3D surface tangent-plane PCA normal** (`strain.cpp:79`): `3×3` symmetric covariance matrix → smallest eigenvalue's unit eigenvector (`col(0)`).
2. **Hencky (logarithmic) strain** (`strain.cpp:654`): `C = F^T F` (`3×3` SPD) → `E_H = 0.5 * Q * diag(log(λ)) * Q^T`.
3. **Biot-Lagrange & Biot-Euler strain** (`strain.cpp:682, 701`): `C = F^T F` or `B = F F^T` (`3×3` SPD) → `U = Q * diag(sqrt(λ)) * Q^T`, `E_B = U - I`.
4. **2D Principal strains** (`strain.cpp:735`): `2×2` symmetric in-plane strain tensor → eigenvalues `λ_1 <= λ_2`.

**Recommended Lagomath API**:
```zig
pub fn SymEigenStack(comptime N: usize, comptime T: type) type {
    return struct {
        /// Eigenvalues sorted in ascending order: values[0] <= ... <= values[N-1].
        values: Vec(N, T),
        /// Columns are unit eigenvectors corresponding to `values` (Q^T Q = I).
        vectors: Mat(N, N, T),
    };
}

/// Computes eigenvalues and eigenvectors of a real symmetric N x N matrix
/// using a closed-form path for N == 2 and cyclic Jacobi rotations for N >= 3.
/// Reads the upper (or full) triangle; assumes A == A^T.
/// Performs no heap allocation.
pub fn eigenSymStack(
    comptime N: usize,
    comptime T: type,
    a: Mat(N, N, T),
) SolveError!SymEigenStack(N, T)

/// Eigenvalues-only fast path (useful for 2x2 principal strains).
pub fn eigenValuesSymStack(
    comptime N: usize,
    comptime T: type,
    a: Mat(N, N, T),
) SolveError!Vec(N, T)
```

**Numerical & performance requirements**:
- **Ascending eigenvalue order** (`values.get(0) <= ... <= values.get(N - 1)`) to match `Eigen::SelfAdjointEigenSolver` directly (so `vectors` column `0` is the PCA surface normal / smallest singular direction).
- **`N == 2` fast path**: exact closed-form `atan2` / numerically stable discriminant (`hypot(a00 - a11, 2*a01)`), avoiding catastrophic cancellation when `a00 ≈ a11`.
- **`N >= 3` path**: cyclic Jacobi with Givens rotations, scaled by `maxAbsStack(N, N, T, a)` (matching `cholesky.zig` / `lu.zig` scaling convention), convergence tolerance `eps * N` on off-diagonal Frobenius norm, max ~50 sweeps.
- **Degenerate / non-finite handling**: return `error.NonFiniteInput` if any entry is NaN/Inf; handle zero matrix cleanly (`values = 0`, `vectors = I`).
- **Orthonormality**: `||Q^T Q - I||_max < 1e-13` and `||A - Q diag(λ) Q^T||_max / ||A||_max < 1e-13` in `f64`.

### 2.2 Rank-Revealing / Column-Pivoted QR Least Squares (Dynamic Rows `M`, Small Fixed Cols `N = 4` or `N = 9`)

**Where used in `pyvale` (`strain/cpp/smooth.cpp:21-50`)**:
- `fit_displacements` fits `Q4` (`N = 4` basis terms: `[1, x, y, xy]`) or `Q9` (`N = 9` basis terms: `[1, x, y, x^2, xy, y^2, x^2 y, x y^2, x^2 y^2]`) to `M` valid subsets in a strain window (`M` varies from `~4` up to `sw_size^2`, typically `9..225`) for 3 right-hand sides (`u`, `v`, `w`) simultaneously.
- `pyvale` normalizes columns by column L2 norm, runs `Eigen::ColPivHouseholderQR`, checks `rank == q`, and solves all 3 RHS columns at once.
- **Why normal equations alone are risky for `Q9` on partial/boundary windows**: `A^T A` squares the condition number (`κ(A^T A) = κ(A)^2`). For `Q9` (`x^2 y^2` terms on partial boundary windows), column-scaled Householder QR with column pivoting is much safer and gives an exact numerical rank check (`rank == N`).

**Recommended Lagomath API** (thin QR on borrowed `M × N` slice/view with fixed comptime `N` so all `R` / `tau` / `perm` scratch stays on the stack, or caller-provided scratch):
```zig
pub fn ColPivQRResult(comptime N: usize, comptime T: type) type {
    return struct {
        rank: usize,
        /// Solution matrix X (N x K) for K right-hand sides (e.g., K = 3 for u, v, w).
        /// Or separate factor + solve functions if factoring once per window.
        ...
    };
}

/// Solves min_X ||A X - B||_F for an M x N matrix A (row-major slice, M >= N)
/// and M x K right-hand side B, using column-pivoted Householder QR in-place
/// on caller-provided mutable scratch buffers `a_work` (len M*N) and `b_work` (len M*K).
/// Returns numerical rank and writes N x K solution to `x_out`.
pub fn solveLeastSquaresColPivQR(
    comptime N: usize,
    comptime K: usize,
    comptime T: type,
    m: usize,
    a_work: []T,
    b_work: []T,
    x_out: *Mat(N, K, T),
) SolveError!usize
```
- **Performance note**: Taking caller-owned mutable slices `a_work` and `b_work` lets Felix allocate per-worker scratch once outside the parallel window loop (zero allocations per window).
- **Rank threshold**: match Eigen's default `tol = max(M, N) * eps * |R[0,0]|` (or accept an optional tolerance), returning `rank` so Felix can reject rank-deficient partial windows (`rank < N`) identically to `pyvale`.

---

## 3. Missing Primitives Required for Phase B (3D Stereo DIC)

### 3.1 Small-Matrix Right Nullspace / Thin SVD (`M × N` with `N = 4` and `N = 9`)

**Where used in `pyvale` (`dic/cpp/stereoutil.cpp`)**:
1. **DLT 3D Triangulation** (`stereoutil.cpp:102`): `A` is `4 × 4` (two camera projection equations per view); solves `min ||A X||` subject to `||X|| = 1` via `Eigen::JacobiSVD<Matrix4d>::matrixV().col(3)`.
2. **4-Point Rectification Homography** (`stereoutil.cpp:677`): `A` is `8 × 9` (4 point correspondences); solves `min ||A h||` subject to `||h|| = 1` via `Eigen::JacobiSVD<MatrixXd>::matrixV().col(8)`.

**Recommended Lagomath API**:
Two clean options (Option 1 is minimal and reuses Section 2.1; Option 2 is more general):

- **Option 1 (Fastest & smallest — reuses `eigenSymStack`)**:
  Provide a dedicated `smallestRightSingularVecStack` helper:
  ```zig
  /// Returns the unit right singular vector corresponding to the smallest
  /// singular value of an M x N matrix A (i.e., argmin_{||v||=1} ||A v||_2).
  /// Suitable for DLT triangulation (4x4) and homography estimation (8x9).
  pub fn smallestRightSingularVecStack(
      comptime M: usize,
      comptime N: usize,
      comptime T: type,
      a: Mat(M, N, T),
  ) SolveError!Vec(N, T)
  ```
  - Can be implemented via one-sided Jacobi SVD on `A` (better conditioning than `A^T A`, avoids squaring `κ(A)`, still ~60 lines, stack-only, zero heap allocation!) or via `eigenSymStack(N, T, A^T A)` when `A` is well-conditioned. **One-sided Jacobi SVD is strongly preferred** for DLT homography (`8×9`) because pixel coordinates `(x, y)` can span `0..4000` unless normalized.

- **Option 2 (Full small-matrix SVD)**:
  ```zig
  pub fn SVDStack(comptime M: usize, comptime N: usize, comptime T: type) type {
      return struct {
          u: Mat(M, N, T),      // thin U (when M >= N)
          s: Vec(N, T),         // singular values in descending order
          v: Mat(N, N, T),      // right singular vectors V (columns)
      };
  }

  pub fn svdStack(
      comptime M: usize,
      comptime N: usize,
      comptime T: type,
      a: Mat(M, N, T),
  ) SolveError!SVDStack(M, N, T)
  ```
  *(Note: for `8×9` homography `M < N`, either support `M < N` by padding 1 zero row to `9×9` or support general `M, N` with `K = @min(M, N)` and full `V: Mat(N, N, T)`.)*

### 3.2 Small Matrix Inverse Convenience Helper (Optional Nice-to-Have)

**Where used**:
- `F = K1^{-T} t_x R K0^{-1}` (`3×3` inverse of `K0` and `K1` in `stereoutil.cpp`)
- `Almansi` strain uses `F^{-1}` (`3×3` inverse in `strain.cpp`)
- `Lagomath` already has `Mat33Ops` — verify/expose `invertMat33(mat: Mat(3, 3, T)) SolveError!Mat(3, 3, T)` (or Felix can call `solveLUStack` on the 3 basis vectors). A direct closed-form cofactor `3×3` inverse in `Mat33Ops` is faster and cleaner for both `strain.zig` and `stereo.zig`.

---

## 4. Priority Summary & Verification Checklist for Lagomath

| Priority | Primitive | Sizes Needed | Used By |
| :--- | :--- | :--- | :--- |
| **P0** | `eigenSymStack` / `eigenValuesSymStack` | `N = 2, 3` (generic `N`) | Phase A (PCA normal, Hencky, Biot, principal strains) |
| **P0** | `solveLeastSquaresColPivQR` (in-place scratch) | `M × 4`, `M × 9`, `K = 3` | Phase A (`Q4` & `Q9` strain window smoothing) |
| **P1** | `smallestRightSingularVecStack` (or `svdStack`) | `4 × 4`, `8 × 9` | Phase B (DLT triangulation, rectification homography) |
| **P2** | `Mat33Ops.invert` (closed-form checked `3×3` inverse) | `3 × 3` | Phase A (Almansi `F^{-1}`), Phase B (`K0^{-1}`, `K1^{-1}`) |

### Recommended Lagomath Verification Tests
1. **`eigenSymStack`**:
   - `2×2` and `3×3` diagonal, repeated eigenvalues, negative eigenvalues, rotated SPD matrices (`Q D Q^T`), and near-degenerate `a00 ≈ a11` matrices.
   - Verify ascending order, `||Q^T Q - I||_max < 1e-13`, and `||A Q - Q D||_max / ||A||_max < 1e-13`.
2. **`solveLeastSquaresColPivQR`**:
   - Exact polynomial recovery for `Q4` (`M = 9, 25`) and `Q9` (`M = 9, 25, 49`) with `K = 3` RHS columns.
   - Rank-deficient inputs (e.g., collinear points or `M < N` / duplicate columns) return `rank < N` without NaN/Inf.
3. **`smallestRightSingularVecStack` / `svdStack`**:
   - Exact `4×4` synthetic stereo DLT triangulation recovering known 3D point `(X, Y, Z)` to `< 1e-12`.
   - Exact `8×9` 4-point planar homography recovering known `H` (up to scale) with `||A h||_2 < 1e-12` and `||h||_2 == 1`.
