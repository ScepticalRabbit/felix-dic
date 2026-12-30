#ifndef FELIX_HIP_ICGN_HPP
#define FELIX_HIP_ICGN_HPP

#include "bspline_hip.hpp"
#include "hermite_hip.hpp"
#include "felix_hip.h"
#include "multiwindow_hip.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace felix_hip {

static constexpr int FELIX_CRIT_SSD = 0;
static constexpr int FELIX_CRIT_NSSD = 1;
static constexpr int FELIX_CRIT_ZNSSD = 2;

static constexpr int FELIX_SHAPE_RIGID = 0;
static constexpr int FELIX_SHAPE_AFFINE = 1;
static constexpr int FELIX_SHAPE_QUAD = 2;

static constexpr int FELIX_OPT_ICGN = 0;
static constexpr int FELIX_OPT_FALM = 1;

template <typename T>
__device__ __forceinline__ bool isOutOfFrameDevice(
    int policy,
    T cx,
    T cy,
    T init_u,
    T init_v,
    T half_x,
    T half_y,
    T img_w,
    T img_h
) {
    if (policy == 0) {
        return false;
    }
    const T px = cx + init_u;
    const T py = cy + init_v;
    if (policy == 1) {
        return px < static_cast<T>(0.0) || px > (img_w - static_cast<T>(1.0)) ||
               py < static_cast<T>(0.0) || py > (img_h - static_cast<T>(1.0));
    }
    return px < half_x || px > (img_w - static_cast<T>(1.0) - half_x) ||
           py < half_y || py > (img_h - static_cast<T>(1.0) - half_y);
}

template <typename T, int N>
__device__ __forceinline__ bool factorCholeskyN(const T A[N][N], T L[N][N]) {
    for (int rr = 0; rr < N; ++rr) {
        for (int cc = 0; cc < N; ++cc) {
            L[rr][cc] = static_cast<T>(0.0);
        }
    }
    const T pivot_eps = (sizeof(T) == sizeof(float))
        ? static_cast<T>(1e-12)
        : static_cast<T>(1e-18);
    for (int ii = 0; ii < N; ++ii) {
        for (int jj = 0; jj <= ii; ++jj) {
            T sum = A[ii][jj];
            for (int kk = 0; kk < jj; ++kk) {
                sum -= L[ii][kk] * L[jj][kk];
            }
            if (ii == jj) {
                if (!(sum > pivot_eps) || !isfinite(sum)) {
                    return false;
                }
                L[ii][jj] = sqrt(sum);
            } else {
                L[ii][jj] = sum / L[jj][jj];
            }
        }
    }
    return true;
}

template <typename T, int N>
__device__ __forceinline__ void solveCholeskyN(const T L[N][N], const T b[N], T x[N]) {
    T y[N];
    for (int ii = 0; ii < N; ++ii) {
        T sum = b[ii];
        for (int kk = 0; kk < ii; ++kk) {
            sum -= L[ii][kk] * y[kk];
        }
        y[ii] = sum / L[ii][ii];
    }
    for (int ii = N - 1; ii >= 0; --ii) {
        T sum = y[ii];
        for (int kk = ii + 1; kk < N; ++kk) {
            sum -= L[kk][ii] * x[kk];
        }
        x[ii] = sum / L[ii][ii];
    }
}

template <typename T, int N>
__device__ __forceinline__ bool solveLuN(const T A_in[N][N], const T b_in[N], T x[N]) {
    T A[N][N];
    T b[N];
    for (int rr = 0; rr < N; ++rr) {
        b[rr] = b_in[rr];
        for (int cc = 0; cc < N; ++cc) {
            A[rr][cc] = A_in[rr][cc];
        }
    }
    const T pivot_eps = (sizeof(T) == sizeof(float))
        ? static_cast<T>(1e-12)
        : static_cast<T>(1e-18);
    for (int col = 0; col < N; ++col) {
        int piv = col;
        T max_v = fabs(A[col][col]);
        for (int row = col + 1; row < N; ++row) {
            const T v = fabs(A[row][col]);
            if (v > max_v) {
                max_v = v;
                piv = row;
            }
        }
        if (!(max_v > pivot_eps) || !isfinite(max_v)) {
            return false;
        }
        if (piv != col) {
            for (int cc = col; cc < N; ++cc) {
                const T tmp = A[col][cc];
                A[col][cc] = A[piv][cc];
                A[piv][cc] = tmp;
            }
            const T tb = b[col];
            b[col] = b[piv];
            b[piv] = tb;
        }
        const T inv_diag = static_cast<T>(1.0) / A[col][col];
        for (int row = col + 1; row < N; ++row) {
            const T factor = A[row][col] * inv_diag;
            for (int cc = col + 1; cc < N; ++cc) {
                A[row][cc] -= factor * A[col][cc];
            }
            b[row] -= factor * b[col];
        }
    }
    for (int row = N - 1; row >= 0; --row) {
        T sum = b[row];
        for (int cc = row + 1; cc < N; ++cc) {
            sum -= A[row][cc] * x[cc];
        }
        x[row] = sum / A[row][row];
    }
    return true;
}

template <typename T, int N>
__device__ __forceinline__ void warpPixelDevice(
    T lx,
    T ly,
    const T params[N],
    T* wx_out,
    T* wy_out
) {
    if constexpr (N == 2) {
        *wx_out = params[0] + lx;
        *wy_out = params[1] + ly;
    } else if constexpr (N == 6) {
        *wx_out = params[0] + (static_cast<T>(1.0) + params[2]) * lx + params[3] * ly;
        *wy_out = params[1] + params[4] * lx + (static_cast<T>(1.0) + params[5]) * ly;
    } else {
        const T xx = lx * lx;
        const T xy = lx * ly;
        const T yy = ly * ly;
        *wx_out = params[0] + (static_cast<T>(1.0) + params[2]) * lx + params[3] * ly +
                  params[6] * xx + params[7] * xy + params[8] * yy;
        *wy_out = params[1] + params[4] * lx + (static_cast<T>(1.0) + params[5]) * ly +
                  params[9] * xx + params[10] * xy + params[11] * yy;
    }
}

template <typename T, int N>
__device__ __forceinline__ void getDshapeDpDevice(
    T lx,
    T ly,
    T dfdx,
    T dfdy,
    T dfdp[N]
) {
    dfdp[0] = dfdx;
    dfdp[1] = dfdy;
    if constexpr (N >= 6) {
        dfdp[2] = dfdx * lx;
        dfdp[3] = dfdx * ly;
        dfdp[4] = dfdy * lx;
        dfdp[5] = dfdy * ly;
    }
    if constexpr (N == 12) {
        const T xx = lx * lx;
        const T xy = lx * ly;
        const T yy = ly * ly;
        dfdp[6] = dfdx * xx;
        dfdp[7] = dfdx * xy;
        dfdp[8] = dfdx * yy;
        dfdp[9] = dfdy * xx;
        dfdp[10] = dfdy * xy;
        dfdp[11] = dfdy * yy;
    }
}

template <typename T>
__device__ __forceinline__ bool invert2x2Device(const T mat[2][2], T inv[2][2]) {
    const T det = mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0];
    const T det_eps = (sizeof(T) == sizeof(float))
        ? static_cast<T>(1e-10)
        : static_cast<T>(1e-14);
    if (!(fabs(det) >= det_eps) || !isfinite(det)) {
        return false;
    }
    inv[0][0] = mat[1][1] / det;
    inv[0][1] = -mat[0][1] / det;
    inv[1][0] = -mat[1][0] / det;
    inv[1][1] = mat[0][0] / det;
    return true;
}

template <typename T>
__device__ __forceinline__ void quadJacDevice(
    const T params[12],
    T cx,
    T cy,
    T jac[2][2]
) {
    jac[0][0] = static_cast<T>(1.0) + params[2] +
                static_cast<T>(2.0) * params[6] * cx + params[7] * cy;
    jac[0][1] = params[3] + params[7] * cx + static_cast<T>(2.0) * params[8] * cy;
    jac[1][0] = params[4] + static_cast<T>(2.0) * params[9] * cx + params[10] * cy;
    jac[1][1] = static_cast<T>(1.0) + params[5] +
                params[10] * cx + static_cast<T>(2.0) * params[11] * cy;
}

template <typename T>
__device__ __forceinline__ void transformQuadDevice(
    T qxx,
    T qxy,
    T qyy,
    const T mat[2][2],
    T out[3]
) {
    const T ax = mat[0][0];
    const T ay = mat[0][1];
    const T bx = mat[1][0];
    const T by = mat[1][1];
    out[0] = qxx * ax * ax + qxy * ax * bx + qyy * bx * bx;
    out[1] = static_cast<T>(2.0) * qxx * ax * ay +
             qxy * (ax * by + ay * bx) +
             static_cast<T>(2.0) * qyy * bx * by;
    out[2] = qxx * ay * ay + qxy * ay * by + qyy * by * by;
}

template <typename T, int N>
__device__ __forceinline__ bool composeInverseDevice(
    const T params[N],
    const T delta_p[N],
    T out[N]
) {
    if constexpr (N == 2) {
        out[0] = params[0] - delta_p[0];
        out[1] = params[1] - delta_p[1];
        return isfinite(out[0]) && isfinite(out[1]);
    } else if constexpr (N == 6) {
        const T a00 = static_cast<T>(1.0) + params[2];
        const T a01 = params[3];
        const T a10 = params[4];
        const T a11 = static_cast<T>(1.0) + params[5];

        const T b00 = static_cast<T>(1.0) + delta_p[2];
        const T b01 = delta_p[3];
        const T b10 = delta_p[4];
        const T b11 = static_cast<T>(1.0) + delta_p[5];

        const T det_b = b00 * b11 - b01 * b10;
        if (!(fabs(det_b) > static_cast<T>(1e-12)) || !isfinite(det_b)) {
            for (int kk = 0; kk < 6; ++kk) out[kk] = params[kk];
            return false;
        }
        const T inv_b00 = b11 / det_b;
        const T inv_b01 = -b01 / det_b;
        const T inv_b10 = -b10 / det_b;
        const T inv_b11 = b00 / det_b;

        const T c00 = a00 * inv_b00 + a01 * inv_b10;
        const T c01 = a00 * inv_b01 + a01 * inv_b11;
        const T c10 = a10 * inv_b00 + a11 * inv_b10;
        const T c11 = a10 * inv_b01 + a11 * inv_b11;

        out[0] = params[0] - (c00 * delta_p[0] + c01 * delta_p[1]);
        out[1] = params[1] - (c10 * delta_p[0] + c11 * delta_p[1]);
        out[2] = c00 - static_cast<T>(1.0);
        out[3] = c01;
        out[4] = c10;
        out[5] = c11 - static_cast<T>(1.0);
        return isfinite(out[0]) && isfinite(out[1]) &&
               isfinite(out[2]) && isfinite(out[3]) &&
               isfinite(out[4]) && isfinite(out[5]);
    } else {
        T center[2] = { static_cast<T>(0.0), static_cast<T>(0.0) };
        const T affine_dp[2][2] = {
            { static_cast<T>(1.0) + delta_p[2], delta_p[3] },
            { delta_p[4], static_cast<T>(1.0) + delta_p[5] },
        };
        T inv_affine_dp[2][2];
        if (invert2x2Device<T>(affine_dp, inv_affine_dp)) {
            center[0] = -(inv_affine_dp[0][0] * delta_p[0] + inv_affine_dp[0][1] * delta_p[1]);
            center[1] = -(inv_affine_dp[1][0] * delta_p[0] + inv_affine_dp[1][1] * delta_p[1]);
        }

        const T newton_eps = (sizeof(T) == sizeof(float))
            ? static_cast<T>(1e-6)
            : static_cast<T>(1e-14);
        for (int it = 0; it < 8; ++it) {
            T vx = static_cast<T>(0.0);
            T vy = static_cast<T>(0.0);
            warpPixelDevice<T, 12>(center[0], center[1], delta_p, &vx, &vy);
            if (fmax(fabs(vx), fabs(vy)) < newton_eps) break;
            T jac[2][2];
            quadJacDevice<T>(delta_p, center[0], center[1], jac);
            T inv_jac[2][2];
            if (!invert2x2Device<T>(jac, inv_jac)) break;
            center[0] -= inv_jac[0][0] * vx + inv_jac[0][1] * vy;
            center[1] -= inv_jac[1][0] * vx + inv_jac[1][1] * vy;
        }

        T dp_jac[2][2];
        quadJacDevice<T>(delta_p, center[0], center[1], dp_jac);
        T inv_dp_jac[2][2];
        if (!invert2x2Device<T>(dp_jac, inv_dp_jac)) {
            for (int kk = 0; kk < 12; ++kk) out[kk] = params[kk];
            return false;
        }

        T dp_quad0[3];
        T dp_quad1[3];
        transformQuadDevice<T>(delta_p[6], delta_p[7], delta_p[8], inv_dp_jac, dp_quad0);
        transformQuadDevice<T>(delta_p[9], delta_p[10], delta_p[11], inv_dp_jac, dp_quad1);

        T inv_quad[2][3];
        for (int kk = 0; kk < 3; ++kk) {
            inv_quad[0][kk] = -(inv_dp_jac[0][0] * dp_quad0[kk] +
                                inv_dp_jac[0][1] * dp_quad1[kk]);
            inv_quad[1][kk] = -(inv_dp_jac[1][0] * dp_quad0[kk] +
                                inv_dp_jac[1][1] * dp_quad1[kk]);
        }

        T p_cx = static_cast<T>(0.0);
        T p_cy = static_cast<T>(0.0);
        warpPixelDevice<T, 12>(center[0], center[1], params, &p_cx, &p_cy);
        T p_jac[2][2];
        quadJacDevice<T>(params, center[0], center[1], p_jac);

        T linear[2][2];
        T quad_terms[2][3];
        for (int rr = 0; rr < 2; ++rr) {
            for (int cc = 0; cc < 2; ++cc) {
                linear[rr][cc] = p_jac[rr][0] * inv_dp_jac[0][cc] +
                                 p_jac[rr][1] * inv_dp_jac[1][cc];
            }
            for (int kk = 0; kk < 3; ++kk) {
                quad_terms[rr][kk] = p_jac[rr][0] * inv_quad[0][kk] +
                                     p_jac[rr][1] * inv_quad[1][kk];
            }
        }

        T p_quad0[3];
        T p_quad1[3];
        transformQuadDevice<T>(params[6], params[7], params[8], inv_dp_jac, p_quad0);
        transformQuadDevice<T>(params[9], params[10], params[11], inv_dp_jac, p_quad1);
        for (int kk = 0; kk < 3; ++kk) {
            quad_terms[0][kk] += p_quad0[kk];
            quad_terms[1][kk] += p_quad1[kk];
        }

        out[0] = p_cx;
        out[1] = p_cy;
        out[2] = linear[0][0] - static_cast<T>(1.0);
        out[3] = linear[0][1];
        out[4] = linear[1][0];
        out[5] = linear[1][1] - static_cast<T>(1.0);
        out[6] = quad_terms[0][0];
        out[7] = quad_terms[0][1];
        out[8] = quad_terms[0][2];
        out[9] = quad_terms[1][0];
        out[10] = quad_terms[1][1];
        out[11] = quad_terms[1][2];

        for (int kk = 0; kk < 12; ++kk) {
            if (!isfinite(out[kk])) return false;
        }
        return true;
    }
}

template <typename InterpT, typename SolverT, int N>
__device__ __forceinline__ bool evalSubsetCostCollaborative(
    const InterpT* __restrict__ coeff_def,
    int px_hori,
    int px_vert,
    int interp_routine,
    int corr_crit,
    SolverT cx,
    SolverT cy,
    int ss_size,
    const SolverT params[N],
    const SolverT* s_f_norm,
    SolverT* s_g,
    SolverT* s_reduce,
    SolverT* mean_def_out,
    SolverT* norm_def_out,
    SolverT* cost_out
) {
    const int num_px = ss_size * ss_size;
    const SolverT half = static_cast<SolverT>(ss_size / 2);

    SolverT local_sum = static_cast<SolverT>(0.0);
    SolverT local_sq_raw = static_cast<SolverT>(0.0);
    for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
        const int yy = idx / ss_size;
        const int xx = idx - yy * ss_size;
        const SolverT lx = static_cast<SolverT>(xx) - half;
        const SolverT ly = static_cast<SolverT>(yy) - half;
        SolverT wx = static_cast<SolverT>(0.0);
        SolverT wy = static_cast<SolverT>(0.0);
        warpPixelDevice<SolverT, N>(lx, ly, params, &wx, &wy);
        const SolverT gv = static_cast<SolverT>(evalInterp<InterpT>(
            interp_routine,
            coeff_def,
            px_hori,
            px_vert,
            static_cast<InterpT>(cx + wx),
            static_cast<InterpT>(cy + wy)
        ));
        s_g[idx] = gv;
        local_sum += gv;
        local_sq_raw += gv * gv;
    }

    SolverT mean_def = static_cast<SolverT>(0.0);
    SolverT norm_def = static_cast<SolverT>(1.0);
    const SolverT norm_eps = (sizeof(SolverT) == sizeof(float))
        ? static_cast<SolverT>(1e-12)
        : static_cast<SolverT>(1e-16);

    if (corr_crit == FELIX_CRIT_ZNSSD) {
        mean_def = blockReduceSum<SolverT>(local_sum, s_reduce) / static_cast<SolverT>(num_px);
        SolverT local_sq = static_cast<SolverT>(0.0);
        for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
            const SolverT diff = s_g[idx] - mean_def;
            local_sq += diff * diff;
        }
        norm_def = sqrt(blockReduceSum<SolverT>(local_sq, s_reduce));
        if (!(norm_def > norm_eps) || !isfinite(norm_def)) {
            *mean_def_out = mean_def;
            *norm_def_out = norm_def;
            *cost_out = static_cast<SolverT>(2.0);
            return false;
        }
    } else if (corr_crit == FELIX_CRIT_NSSD) {
        norm_def = sqrt(blockReduceSum<SolverT>(local_sq_raw, s_reduce));
        if (!(norm_def > norm_eps) || !isfinite(norm_def)) {
            *mean_def_out = static_cast<SolverT>(0.0);
            *norm_def_out = norm_def;
            *cost_out = static_cast<SolverT>(2.0);
            return false;
        }
    }

    const SolverT inv_norm_def = (corr_crit == FELIX_CRIT_SSD)
        ? static_cast<SolverT>(1.0)
        : (static_cast<SolverT>(1.0) / norm_def);
    SolverT local_cost = static_cast<SolverT>(0.0);
    for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
        const SolverT def_v = (corr_crit == FELIX_CRIT_SSD)
            ? s_g[idx]
            : (s_g[idx] - mean_def) * inv_norm_def;
        const SolverT resid = s_f_norm[idx] - def_v;
        local_cost += resid * resid;
    }
    const SolverT cost = blockReduceSum<SolverT>(local_cost, s_reduce);
    *mean_def_out = mean_def;
    *norm_def_out = norm_def;
    *cost_out = cost;
    return isfinite(cost);
}

template <typename T>
__device__ __forceinline__ T computeFinalZnccCollaborative(
    int num_px,
    const T* s_f,
    const T* s_g,
    T* s_reduce
) {
    T local_sum_f = static_cast<T>(0.0);
    T local_sum_g = static_cast<T>(0.0);
    for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
        local_sum_f += s_f[idx];
        local_sum_g += s_g[idx];
    }
    const T mean_f = blockReduceSum<T>(local_sum_f, s_reduce) / static_cast<T>(num_px);
    const T mean_g = blockReduceSum<T>(local_sum_g, s_reduce) / static_cast<T>(num_px);

    T local_ff = static_cast<T>(0.0);
    T local_gg = static_cast<T>(0.0);
    T local_fg = static_cast<T>(0.0);
    for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
        const T df = s_f[idx] - mean_f;
        const T dg = s_g[idx] - mean_g;
        local_ff += df * df;
        local_gg += dg * dg;
        local_fg += df * dg;
    }
    const T sum_ff = blockReduceSum<T>(local_ff, s_reduce);
    const T sum_gg = blockReduceSum<T>(local_gg, s_reduce);
    const T sum_fg = blockReduceSum<T>(local_fg, s_reduce);
    const T denom = sqrt(sum_ff * sum_gg);
    const T eps = (sizeof(T) == sizeof(float))
        ? static_cast<T>(1e-12)
        : static_cast<T>(1e-16);
    if (!(denom > eps) || !isfinite(denom)) {
        return static_cast<T>(0.0);
    }
    return sum_fg / denom;
}

template <typename InterpT, typename SolverT, int N>
__device__ __forceinline__ void solveIcgnWorkgroup(
    const InterpT* __restrict__ coeff_ref,
    const InterpT* __restrict__ coeff_def,
    int px_hori,
    int px_vert,
    int interp_routine,
    int corr_crit,
    SolverT cx,
    SolverT cy,
    int ss_size,
    int max_iter,
    SolverT precision,
    SolverT threshold,
    const SolverT init_params[N],
    SolverT* s_f_norm,
    SolverT* s_dx,
    SolverT* s_dy,
    SolverT* s_g,
    SolverT* out_u,
    SolverT* out_v,
    SolverT* out_cost,
    SolverT* out_ftol,
    SolverT* out_xtol,
    int32_t* out_iter,
    uint8_t* out_converged,
    uint8_t* out_valid,
    SolverT out_p[N]
) {
    using T = SolverT;
    __shared__ T s_reduce[32];
    __shared__ T s_hess[N][N];
    __shared__ T s_chol[N][N];
    __shared__ T s_params[N];
    __shared__ T s_delta_p[N];
    __shared__ T s_trial_p[N];
    __shared__ T s_grad[N];
    __shared__ int s_use_chol;
    __shared__ int s_hess_valid;
    __shared__ int s_stop;
    __shared__ int s_backtrack_done;
    __shared__ T s_cost;
    __shared__ T s_ftol;
    __shared__ T s_xtol;
    __shared__ int s_converged;
    __shared__ int s_iter;

    const int num_px = ss_size * ss_size;
    const T half = static_cast<T>(ss_size / 2);

    if (threadIdx.x < N) {
        s_params[threadIdx.x] = init_params[threadIdx.x];
    }
    __syncthreads();

    // 1. Evaluate reference subset values and gradients.
    T local_sum_f = static_cast<T>(0.0);
    T local_sq_raw = static_cast<T>(0.0);
    for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
        const int yy = idx / ss_size;
        const int xx = idx - yy * ss_size;
        const T lx = static_cast<T>(xx) - half;
        const T ly = static_cast<T>(yy) - half;
        InterpT fv_i = static_cast<InterpT>(0.0);
        InterpT dx_i = static_cast<InterpT>(0.0);
        InterpT dy_i = static_cast<InterpT>(0.0);
        evalInterpAndDerivs<InterpT>(
            interp_routine,
            coeff_ref,
            px_hori,
            px_vert,
            static_cast<InterpT>(cx + lx),
            static_cast<InterpT>(cy + ly),
            &fv_i,
            &dx_i,
            &dy_i
        );
        const T fv = static_cast<T>(fv_i);
        s_f_norm[idx] = fv;
        s_dx[idx] = static_cast<T>(dx_i);
        s_dy[idx] = static_cast<T>(dy_i);
        local_sum_f += fv;
        local_sq_raw += fv * fv;
    }
    const T sum_f = blockReduceSum<T>(local_sum_f, s_reduce);
    const T norm_eps = (sizeof(T) == sizeof(float))
        ? static_cast<T>(1e-12)
        : static_cast<T>(1e-16);

    T mean_ref = static_cast<T>(0.0);
    T norm_ref = static_cast<T>(1.0);
    if (corr_crit == FELIX_CRIT_ZNSSD) {
        if (sum_f == static_cast<T>(0.0) || !isfinite(sum_f)) {
            if (threadIdx.x == 0) {
                *out_u = static_cast<T>(0.0);
                *out_v = static_cast<T>(0.0);
                *out_cost = static_cast<T>(0.0);
                *out_ftol = static_cast<T>(0.0);
                *out_xtol = static_cast<T>(0.0);
                *out_iter = 0;
                *out_converged = 0;
                *out_valid = 0;
                for (int kk = 0; kk < N; ++kk) out_p[kk] = static_cast<T>(0.0);
            }
            return;
        }
        mean_ref = sum_f / static_cast<T>(num_px);
        T local_sq_f = static_cast<T>(0.0);
        for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
            const T diff = s_f_norm[idx] - mean_ref;
            local_sq_f += diff * diff;
        }
        norm_ref = sqrt(blockReduceSum<T>(local_sq_f, s_reduce));
    } else if (corr_crit == FELIX_CRIT_NSSD) {
        norm_ref = sqrt(blockReduceSum<T>(local_sq_raw, s_reduce));
    }

    const bool norm_ok = (corr_crit == FELIX_CRIT_SSD) || (norm_ref > norm_eps && isfinite(norm_ref));
    const T scale = (corr_crit == FELIX_CRIT_SSD)
        ? static_cast<T>(1.0)
        : (norm_ok ? (static_cast<T>(1.0) / norm_ref) : static_cast<T>(0.0));

    if (corr_crit != FELIX_CRIT_SSD && norm_ok) {
        for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
            s_f_norm[idx] = (s_f_norm[idx] - mean_ref) * scale;
        }
    }
    __syncthreads();

    // 2. Assemble symmetric NxN Hessian.
    constexpr int NUM_SYM = (N * (N + 1)) / 2;
    T local_h[NUM_SYM];
    for (int kk = 0; kk < NUM_SYM; ++kk) local_h[kk] = static_cast<T>(0.0);

    if (norm_ok) {
        for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
            const int yy = idx / ss_size;
            const int xx = idx - yy * ss_size;
            const T lx = static_cast<T>(xx) - half;
            const T ly = static_cast<T>(yy) - half;
            T sd[N];
            getDshapeDpDevice<T, N>(lx, ly, s_dx[idx] * scale, s_dy[idx] * scale, sd);
            int sym = 0;
            for (int rr = 0; rr < N; ++rr) {
                const T sr = sd[rr];
                for (int cc = rr; cc < N; ++cc) {
                    local_h[sym++] += sr * sd[cc];
                }
            }
        }
    }

    {
        int sym = 0;
        for (int rr = 0; rr < N; ++rr) {
            for (int cc = rr; cc < N; ++cc) {
                const T val = blockReduceSum<T>(local_h[sym++], s_reduce);
                if (threadIdx.x == 0) {
                    s_hess[rr][cc] = val;
                    s_hess[cc][rr] = val;
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        s_hess_valid = 0;
        s_use_chol = 0;
        if (norm_ok) {
            if (factorCholeskyN<T, N>(s_hess, s_chol)) {
                s_use_chol = 1;
                s_hess_valid = 1;
            } else {
                T dummy_b[N];
                T dummy_x[N];
                for (int kk = 0; kk < N; ++kk) dummy_b[kk] = static_cast<T>(0.0);
                if (solveLuN<T, N>(s_hess, dummy_b, dummy_x)) {
                    s_hess_valid = 1;
                }
            }
        }
        s_stop = (s_hess_valid == 0) ? 1 : 0;
        s_cost = static_cast<T>(0.0);
        s_ftol = static_cast<T>(0.0);
        s_xtol = static_cast<T>(0.0);
        s_converged = 0;
        s_iter = 0;
    }
    __syncthreads();

    // 3. IC-GN iteration loop.
    for (int it = 0; it < max_iter; ++it) {
        if (s_stop != 0) break;

        T cur_mean = static_cast<T>(0.0);
        T cur_norm = static_cast<T>(1.0);
        T cur_cost = static_cast<T>(0.0);
        const bool cur_valid = evalSubsetCostCollaborative<InterpT, SolverT, N>(
            coeff_def,
            px_hori,
            px_vert,
            interp_routine,
            corr_crit,
            cx,
            cy,
            ss_size,
            s_params,
            s_f_norm,
            s_g,
            s_reduce,
            &cur_mean,
            &cur_norm,
            &cur_cost
        );
        if (!cur_valid) break;

        const T inv_cur_norm = (corr_crit == FELIX_CRIT_SSD)
            ? static_cast<T>(1.0)
            : (static_cast<T>(1.0) / cur_norm);
        T local_g[N];
        for (int kk = 0; kk < N; ++kk) local_g[kk] = static_cast<T>(0.0);

        for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
            const int yy = idx / ss_size;
            const int xx = idx - yy * ss_size;
            const T lx = static_cast<T>(xx) - half;
            const T ly = static_cast<T>(yy) - half;
            const T def_v = (corr_crit == FELIX_CRIT_SSD)
                ? s_g[idx]
                : (s_g[idx] - cur_mean) * inv_cur_norm;
            const T resid = s_f_norm[idx] - def_v;
            T sd[N];
            getDshapeDpDevice<T, N>(lx, ly, s_dx[idx] * scale, s_dy[idx] * scale, sd);
            for (int kk = 0; kk < N; ++kk) {
                local_g[kk] += sd[kk] * resid;
            }
        }
        for (int kk = 0; kk < N; ++kk) {
            const T gval = blockReduceSum<T>(local_g[kk], s_reduce);
            if (threadIdx.x == 0) s_grad[kk] = gval;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            T rhs[N];
            for (int kk = 0; kk < N; ++kk) rhs[kk] = -s_grad[kk];
            bool solved = false;
            if (s_use_chol != 0) {
                solveCholeskyN<T, N>(s_chol, rhs, s_delta_p);
                solved = true;
            } else {
                solved = solveLuN<T, N>(s_hess, rhs, s_delta_p);
            }
            if (!solved) {
                for (int kk = 0; kk < N; ++kk) s_delta_p[kk] = static_cast<T>(0.0);
            }
            s_backtrack_done = composeInverseDevice<T, N>(s_params, s_delta_p, s_trial_p) ? 1 : 0;
        }
        __syncthreads();

        T trial_mean = static_cast<T>(0.0);
        T trial_norm = static_cast<T>(1.0);
        T trial_cost = static_cast<T>(0.0);
        bool trial_valid = (s_backtrack_done != 0) && evalSubsetCostCollaborative<InterpT, SolverT, N>(
            coeff_def,
            px_hori,
            px_vert,
            interp_routine,
            corr_crit,
            cx,
            cy,
            ss_size,
            s_trial_p,
            s_f_norm,
            s_g,
            s_reduce,
            &trial_mean,
            &trial_norm,
            &trial_cost
        );

        for (int bt = 0; bt < 8; ++bt) {
            if (trial_valid && isfinite(trial_cost) && trial_cost <= cur_cost) break;
            if (threadIdx.x == 0) {
                for (int kk = 0; kk < N; ++kk) s_delta_p[kk] *= static_cast<T>(0.5);
                s_backtrack_done = composeInverseDevice<T, N>(s_params, s_delta_p, s_trial_p) ? 1 : 0;
            }
            __syncthreads();
            trial_valid = (s_backtrack_done != 0) && evalSubsetCostCollaborative<InterpT, SolverT, N>(
                coeff_def,
                px_hori,
                px_vert,
                interp_routine,
                corr_crit,
                cx,
                cy,
                ss_size,
                s_trial_p,
                s_f_norm,
                s_g,
                s_reduce,
                &trial_mean,
                &trial_norm,
                &trial_cost
            );
        }

        if (threadIdx.x == 0) {
            if (!trial_valid || !isfinite(trial_cost) || trial_cost > cur_cost) {
                for (int kk = 0; kk < N; ++kk) {
                    s_trial_p[kk] = s_params[kk];
                    s_delta_p[kk] = static_cast<T>(0.0);
                }
                trial_cost = cur_cost;
            }
            T dp_sq = static_cast<T>(0.0);
            T p_sq = static_cast<T>(0.0);
            for (int kk = 0; kk < N; ++kk) {
                dp_sq += s_delta_p[kk] * s_delta_p[kk];
                p_sq += s_params[kk] * s_params[kk];
            }
            const T eps_tol = static_cast<T>(1e-10);
            s_xtol = sqrt(dp_sq) / (sqrt(p_sq) + eps_tol);
            s_ftol = fabs(trial_cost - cur_cost) / (fabs(cur_cost) + eps_tol);
            for (int kk = 0; kk < N; ++kk) s_params[kk] = s_trial_p[kk];
            s_cost = trial_cost;
            s_iter = it + 1;
            const bool conv = (s_xtol < precision) && (s_ftol < precision);
            s_converged = conv ? 1 : 0;
            if (conv) s_stop = 1;
        }
        __syncthreads();
    }

    // Re-evaluate s_g at final s_params for exact ZNCC computation.
    T final_mean = static_cast<T>(0.0);
    T final_norm = static_cast<T>(1.0);
    T final_cost = static_cast<T>(0.0);
    const bool final_ok = evalSubsetCostCollaborative<InterpT, SolverT, N>(
        coeff_def,
        px_hori,
        px_vert,
        interp_routine,
        corr_crit,
        cx,
        cy,
        ss_size,
        s_params,
        s_f_norm,
        s_g,
        s_reduce,
        &final_mean,
        &final_norm,
        &final_cost
    );

    const T zncc_val = final_ok
        ? computeFinalZnccCollaborative<T>(num_px, s_f_norm, s_g, s_reduce)
        : static_cast<T>(0.0);

    if (threadIdx.x == 0) {
        const T u_val = s_params[0];
        const T v_val = s_params[1];
        const bool in_bounds = isfinite(u_val) && isfinite(v_val) &&
                               fabs(u_val) <= static_cast<T>(px_hori) &&
                               fabs(v_val) <= static_cast<T>(px_vert);
        const bool valid = in_bounds && (zncc_val >= threshold);
        *out_u = u_val;
        *out_v = v_val;
        *out_cost = zncc_val;
        *out_ftol = s_ftol;
        *out_xtol = s_xtol;
        *out_iter = s_iter;
        *out_converged = static_cast<uint8_t>(s_converged);
        *out_valid = valid ? 1 : 0;
        for (int kk = 0; kk < N; ++kk) out_p[kk] = s_params[kk];
    }
}

template <typename InterpT, typename SolverT, int N>
__device__ __forceinline__ void solveFalmWorkgroup(
    const InterpT* __restrict__ coeff_ref,
    const InterpT* __restrict__ coeff_def,
    int px_hori,
    int px_vert,
    int interp_routine,
    int corr_crit,
    SolverT cx,
    SolverT cy,
    int ss_size,
    int max_iter,
    SolverT precision,
    SolverT threshold,
    const SolverT init_params[N],
    SolverT* s_f,
    SolverT* s_dx,
    SolverT* s_dy,
    SolverT* s_g,
    SolverT* out_u,
    SolverT* out_v,
    SolverT* out_cost,
    SolverT* out_ftol,
    SolverT* out_xtol,
    int32_t* out_iter,
    uint8_t* out_converged,
    uint8_t* out_valid,
    SolverT out_p[N]
) {
    using T = SolverT;
    __shared__ T s_reduce[32];
    __shared__ T s_hess[N][N];
    __shared__ T s_chol[N][N];
    __shared__ T s_params[N];
    __shared__ T s_delta_p[N];
    __shared__ T s_trial_p[N];
    __shared__ T s_grad[N];
    __shared__ T s_lambda;
    __shared__ T s_ftol;
    __shared__ T s_xtol;
    __shared__ int s_converged;
    __shared__ int s_iter;
    __shared__ int s_stop;
    __shared__ int s_cost_valid;

    const int num_px = ss_size * ss_size;
    const T half = static_cast<T>(ss_size / 2);
    const T inv_n = static_cast<T>(1.0) / static_cast<T>(num_px);

    if (threadIdx.x < N) {
        s_params[threadIdx.x] = init_params[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        s_lambda = static_cast<T>(0.01);
        s_ftol = static_cast<T>(0.0);
        s_xtol = static_cast<T>(0.0);
        s_converged = 0;
        s_iter = 0;
        s_stop = 0;
        s_cost_valid = 1;
    }
    __syncthreads();

    // Sample reference subset values into s_f.
    T local_sum_ref = static_cast<T>(0.0);
    T local_sq_ref_raw = static_cast<T>(0.0);
    for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
        const int yy = idx / ss_size;
        const int xx = idx - yy * ss_size;
        const T lx = static_cast<T>(xx) - half;
        const T ly = static_cast<T>(yy) - half;
        const T fv = static_cast<T>(evalInterp<InterpT>(
            interp_routine,
            coeff_ref,
            px_hori,
            px_vert,
            static_cast<InterpT>(cx + lx),
            static_cast<InterpT>(cy + ly)
        ));
        s_f[idx] = fv;
        local_sum_ref += fv;
        local_sq_ref_raw += fv * fv;
    }
    const T sum_ref = blockReduceSum<T>(local_sum_ref, s_reduce);
    const T sq_ref_raw = blockReduceSum<T>(local_sq_ref_raw, s_reduce);

    T mean_ref = static_cast<T>(0.0);
    T sum_sq_ref = sq_ref_raw;
    if (corr_crit == FELIX_CRIT_ZNSSD) {
        mean_ref = sum_ref * inv_n;
        T local_sq = static_cast<T>(0.0);
        for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
            const T dr = s_f[idx] - mean_ref;
            local_sq += dr * dr;
        }
        sum_sq_ref = blockReduceSum<T>(local_sq, s_reduce);
    }

    constexpr int NUM_SYM = (N * (N + 1)) / 2;

    for (int it = 0; it < max_iter; ++it) {
        if (s_stop != 0) break;

        T local_sum_def = static_cast<T>(0.0);
        T local_sq_def_raw = static_cast<T>(0.0);
        for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
            const int yy = idx / ss_size;
            const int xx = idx - yy * ss_size;
            const T lx = static_cast<T>(xx) - half;
            const T ly = static_cast<T>(yy) - half;
            T wx = static_cast<T>(0.0);
            T wy = static_cast<T>(0.0);
            warpPixelDevice<T, N>(lx, ly, s_params, &wx, &wy);
            InterpT gv_i = static_cast<InterpT>(0.0);
            InterpT dx_i = static_cast<InterpT>(0.0);
            InterpT dy_i = static_cast<InterpT>(0.0);
            evalInterpAndDerivs<InterpT>(
                interp_routine,
                coeff_def,
                px_hori,
                px_vert,
                static_cast<InterpT>(cx + wx),
                static_cast<InterpT>(cy + wy),
                &gv_i,
                &dx_i,
                &dy_i
            );
            const T gv = static_cast<T>(gv_i);
            s_g[idx] = gv;
            s_dx[idx] = static_cast<T>(dx_i);
            s_dy[idx] = static_cast<T>(dy_i);
            local_sum_def += gv;
            local_sq_def_raw += gv * gv;
        }
        const T sum_def = blockReduceSum<T>(local_sum_def, s_reduce);
        const T sq_def_raw = blockReduceSum<T>(local_sq_def_raw, s_reduce);

        T mean_def = static_cast<T>(0.0);
        T inv_norm_ref = static_cast<T>(1.0);
        T inv_norm_def = static_cast<T>(1.0);
        bool step_ok = true;

        if (corr_crit == FELIX_CRIT_ZNSSD) {
            mean_def = sum_def * inv_n;
            T local_sq = static_cast<T>(0.0);
            for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
                const T dd = s_g[idx] - mean_def;
                local_sq += dd * dd;
            }
            const T sum_sq_def = blockReduceSum<T>(local_sq, s_reduce);
            if (!(sum_sq_def >= static_cast<T>(1e-12)) || !(sum_sq_ref >= static_cast<T>(1e-12))) {
                step_ok = false;
            } else {
                inv_norm_ref = static_cast<T>(1.0) / sqrt(sum_sq_ref);
                inv_norm_def = static_cast<T>(1.0) / sqrt(sum_sq_def);
            }
        } else if (corr_crit == FELIX_CRIT_NSSD) {
            if (!(sq_def_raw > static_cast<T>(1e-12)) || !(sum_sq_ref > static_cast<T>(1e-12))) {
                step_ok = false;
            } else {
                inv_norm_ref = static_cast<T>(1.0) / sqrt(sum_sq_ref);
                inv_norm_def = static_cast<T>(1.0) / sqrt(sq_def_raw);
            }
        }

        if (!step_ok) {
            if (threadIdx.x == 0) {
                s_cost_valid = 0;
                s_stop = 1;
            }
            __syncthreads();
            break;
        }

        const T hess_scale = (corr_crit == FELIX_CRIT_SSD)
            ? static_cast<T>(1.0)
            : (inv_norm_def * inv_norm_def);
        T local_costp = static_cast<T>(0.0);
        T local_grad[N];
        T local_h[NUM_SYM];
        for (int kk = 0; kk < N; ++kk) local_grad[kk] = static_cast<T>(0.0);
        for (int kk = 0; kk < NUM_SYM; ++kk) local_h[kk] = static_cast<T>(0.0);

        for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
            const int yy = idx / ss_size;
            const int xx = idx - yy * ss_size;
            const T lx = static_cast<T>(xx) - half;
            const T ly = static_cast<T>(yy) - half;
            T wx = static_cast<T>(0.0);
            T wy = static_cast<T>(0.0);
            warpPixelDevice<T, N>(lx, ly, s_params, &wx, &wy);
            T dfdp[N];
            getDshapeDpDevice<T, N>(wx, wy, s_dx[idx], s_dy[idx], dfdp);

            const T ref_n = (s_f[idx] - mean_ref) * inv_norm_ref;
            const T def_n = (s_g[idx] - mean_def) * inv_norm_def;
            const T diff = ref_n - def_n;
            local_costp += diff * diff;
            const T dcost_df = (corr_crit == FELIX_CRIT_SSD) ? -diff : (-inv_norm_def * diff);

            int sym = 0;
            for (int rr = 0; rr < N; ++rr) {
                local_grad[rr] += dcost_df * dfdp[rr];
                const T dfdp_r = dfdp[rr];
                for (int cc = rr; cc < N; ++cc) {
                    local_h[sym++] += hess_scale * dfdp_r * dfdp[cc];
                }
            }
        }

        const T costp = blockReduceSum<T>(local_costp, s_reduce);
        for (int kk = 0; kk < N; ++kk) {
            const T gv = blockReduceSum<T>(local_grad[kk], s_reduce);
            if (threadIdx.x == 0) s_grad[kk] = gv;
        }
        {
            int sym = 0;
            for (int rr = 0; rr < N; ++rr) {
                for (int cc = rr; cc < N; ++cc) {
                    const T hv = blockReduceSum<T>(local_h[sym++], s_reduce);
                    if (threadIdx.x == 0) {
                        s_hess[rr][cc] = hv;
                        s_hess[cc][rr] = hv;
                    }
                }
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            for (int rr = 0; rr < N; ++rr) {
                s_hess[rr][rr] += s_lambda * s_hess[rr][rr];
            }
            bool solved = false;
            if (factorCholeskyN<T, N>(s_hess, s_chol)) {
                solveCholeskyN<T, N>(s_chol, s_grad, s_delta_p);
                solved = true;
            } else {
                solved = solveLuN<T, N>(s_hess, s_grad, s_delta_p);
            }
            if (!solved) {
                for (int kk = 0; kk < N; ++kk) s_delta_p[kk] = static_cast<T>(0.0);
            }
            for (int kk = 0; kk < N; ++kk) {
                s_trial_p[kk] = s_params[kk] - s_delta_p[kk];
            }
        }
        __syncthreads();

        // Evaluate trial cost at s_trial_p.
        T local_t_sum = static_cast<T>(0.0);
        T local_t_sq = static_cast<T>(0.0);
        for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
            const int yy = idx / ss_size;
            const int xx = idx - yy * ss_size;
            const T lx = static_cast<T>(xx) - half;
            const T ly = static_cast<T>(yy) - half;
            T wx = static_cast<T>(0.0);
            T wy = static_cast<T>(0.0);
            warpPixelDevice<T, N>(lx, ly, s_trial_p, &wx, &wy);
            const T gv = static_cast<T>(evalInterp<InterpT>(
                interp_routine,
                coeff_def,
                px_hori,
                px_vert,
                static_cast<InterpT>(cx + wx),
                static_cast<InterpT>(cy + wy)
            ));
            s_g[idx] = gv;
            local_t_sum += gv;
            local_t_sq += gv * gv;
        }
        const T trial_sum = blockReduceSum<T>(local_t_sum, s_reduce);
        const T trial_sq_raw = blockReduceSum<T>(local_t_sq, s_reduce);

        T costpdp = static_cast<T>(0.0);
        bool trial_ok = true;
        if (corr_crit == FELIX_CRIT_SSD) {
            T local_c = static_cast<T>(0.0);
            for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
                const T diff = s_f[idx] - s_g[idx];
                local_c += diff * diff;
            }
            costpdp = blockReduceSum<T>(local_c, s_reduce);
        } else if (corr_crit == FELIX_CRIT_NSSD) {
            if (!(trial_sq_raw > static_cast<T>(1e-12))) {
                trial_ok = false;
            } else {
                const T inv_trial = static_cast<T>(1.0) / sqrt(trial_sq_raw);
                T local_c = static_cast<T>(0.0);
                for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
                    const T diff = s_f[idx] * inv_norm_ref - s_g[idx] * inv_trial;
                    local_c += diff * diff;
                }
                costpdp = blockReduceSum<T>(local_c, s_reduce);
            }
        } else {
            const T trial_mean = trial_sum * inv_n;
            T local_sq = static_cast<T>(0.0);
            for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
                const T dd = s_g[idx] - trial_mean;
                local_sq += dd * dd;
            }
            const T trial_sq = blockReduceSum<T>(local_sq, s_reduce);
            if (!(trial_sq > static_cast<T>(1e-12))) {
                trial_ok = false;
            } else {
                const T inv_trial = static_cast<T>(1.0) / sqrt(trial_sq);
                T local_c = static_cast<T>(0.0);
                for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
                    const T ref_n = (s_f[idx] - mean_ref) * inv_norm_ref;
                    const T def_n = (s_g[idx] - trial_mean) * inv_trial;
                    const T diff = ref_n - def_n;
                    local_c += diff * diff;
                }
                costpdp = blockReduceSum<T>(local_c, s_reduce);
            }
        }

        if (!trial_ok) {
            if (threadIdx.x == 0) {
                s_cost_valid = 0;
                s_stop = 1;
            }
            __syncthreads();
            break;
        }

        if (threadIdx.x == 0) {
            if (costp < costpdp) {
                s_lambda *= static_cast<T>(2.0);
            } else {
                s_lambda *= static_cast<T>(0.5);
                for (int kk = 0; kk < N; ++kk) s_params[kk] = s_trial_p[kk];
            }
            T dp_sq = static_cast<T>(0.0);
            T p_sq = static_cast<T>(0.0);
            for (int kk = 0; kk < N; ++kk) {
                dp_sq += s_delta_p[kk] * s_delta_p[kk];
                p_sq += s_params[kk] * s_params[kk];
            }
            const T eps_tol = static_cast<T>(1e-10);
            s_xtol = sqrt(dp_sq) / (sqrt(p_sq) + eps_tol);
            s_ftol = fabs(costpdp - costp) / (fabs(costp) + eps_tol);
            const bool conv = (s_xtol < precision) && (s_ftol < precision);
            s_converged = conv ? 1 : 0;
            if (conv) {
                s_stop = 1;
            } else {
                s_iter = it + 1;
            }
        }
        __syncthreads();
    }

    const T zncc_val = computeFinalZnccCollaborative<T>(num_px, s_f, s_g, s_reduce);

    if (threadIdx.x == 0) {
        const T u_val = s_params[0];
        const T v_val = s_params[1];
        const bool in_bounds = isfinite(u_val) && isfinite(v_val) &&
                               fabs(u_val) <= static_cast<T>(px_hori) &&
                               fabs(v_val) <= static_cast<T>(px_vert);
        const bool valid = (s_cost_valid != 0) && in_bounds && (zncc_val >= threshold);
        *out_u = u_val;
        *out_v = v_val;
        *out_cost = zncc_val;
        *out_ftol = s_ftol;
        *out_xtol = s_xtol;
        *out_iter = s_iter;
        *out_converged = static_cast<uint8_t>(s_converged);
        *out_valid = valid ? 1 : 0;
        for (int kk = 0; kk < N; ++kk) out_p[kk] = s_params[kk];
    }
}

template <typename InterpT, typename SolverT, int N>
__global__ void rasterIcgnKernel(
    const InterpT* __restrict__ coeff_ref,
    const InterpT* __restrict__ coeff_def,
    int px_hori,
    int px_vert,
    int interp_routine,
    int corr_crit,
    int optimizer_kind,
    const InterpT* __restrict__ coords,
    const uint8_t* __restrict__ active_ss,
    const InterpT* __restrict__ init_u_arr,
    const InterpT* __restrict__ init_v_arr,
    size_t ss_offset,
    size_t num_ss,
    int ss_size,
    int max_iter,
    SolverT precision,
    SolverT threshold,
    int out_of_frame_policy,
    SolverT* __restrict__ out_u,
    SolverT* __restrict__ out_v,
    SolverT* __restrict__ out_cost,
    SolverT* __restrict__ out_ftol,
    SolverT* __restrict__ out_xtol,
    int32_t* __restrict__ out_iter,
    uint8_t* __restrict__ out_converged,
    uint8_t* __restrict__ out_valid,
    SolverT* __restrict__ out_p,
    uint32_t* __restrict__ failed_list,
    uint32_t* __restrict__ failed_count
) {
    using T = SolverT;
    const size_t ss = ss_offset + static_cast<size_t>(blockIdx.x);
    if (ss >= num_ss) return;

    extern __shared__ unsigned char s_raw[];
    const int num_px = ss_size * ss_size;
    T* s_f_norm = reinterpret_cast<T*>(s_raw);
    T* s_dx = s_f_norm + num_px;
    T* s_dy = s_dx + num_px;
    T* s_g = s_dy + num_px;

    if (!active_ss[ss]) {
        if (threadIdx.x == 0) {
            out_u[ss] = static_cast<T>(0.0);
            out_v[ss] = static_cast<T>(0.0);
            out_cost[ss] = static_cast<T>(0.0);
            out_ftol[ss] = static_cast<T>(0.0);
            out_xtol[ss] = static_cast<T>(0.0);
            out_iter[ss] = 0;
            out_converged[ss] = 0;
            out_valid[ss] = 0;
            for (int kk = 0; kk < N; ++kk) out_p[N * ss + kk] = static_cast<T>(0.0);
        }
        return;
    }

    const T cx = static_cast<T>(coords[2 * ss]);
    const T cy = static_cast<T>(coords[2 * ss + 1]);
    const T iu = static_cast<T>(init_u_arr[ss]);
    const T iv = static_cast<T>(init_v_arr[ss]);
    const T half = static_cast<T>(ss_size / 2);

    if (isOutOfFrameDevice<T>(
            out_of_frame_policy,
            cx,
            cy,
            iu,
            iv,
            half,
            half,
            static_cast<T>(px_hori),
            static_cast<T>(px_vert)
        )) {
        if (threadIdx.x == 0) {
            out_u[ss] = static_cast<T>(0.0);
            out_v[ss] = static_cast<T>(0.0);
            out_cost[ss] = static_cast<T>(0.0);
            out_ftol[ss] = static_cast<T>(0.0);
            out_xtol[ss] = static_cast<T>(0.0);
            out_iter[ss] = 0;
            out_converged[ss] = 0;
            out_valid[ss] = 0;
            for (int kk = 0; kk < N; ++kk) out_p[N * ss + kk] = static_cast<T>(0.0);
            if (failed_list != nullptr && failed_count != nullptr) {
                const uint32_t pos = atomicAdd(failed_count, 1u);
                failed_list[pos] = static_cast<uint32_t>(ss);
            }
        }
        return;
    }

    T init_p[N];
    for (int kk = 0; kk < N; ++kk) init_p[kk] = static_cast<T>(0.0);
    init_p[0] = iu;
    init_p[1] = iv;

    T res_u = 0;
    T res_v = 0;
    T res_cost = 0;
    T res_ftol = 0;
    T res_xtol = 0;
    int32_t res_iter = 0;
    uint8_t res_conv = 0;
    uint8_t res_valid = 0;
    T res_p[N];

    if (optimizer_kind == FELIX_OPT_FALM) {
        solveFalmWorkgroup<InterpT, SolverT, N>(
            coeff_ref,
            coeff_def,
            px_hori,
            px_vert,
            interp_routine,
            corr_crit,
            cx,
            cy,
            ss_size,
            max_iter,
            precision,
            threshold,
            init_p,
            s_f_norm,
            s_dx,
            s_dy,
            s_g,
            &res_u,
            &res_v,
            &res_cost,
            &res_ftol,
            &res_xtol,
            &res_iter,
            &res_conv,
            &res_valid,
            res_p
        );
    } else {
        solveIcgnWorkgroup<InterpT, SolverT, N>(
            coeff_ref,
            coeff_def,
            px_hori,
            px_vert,
            interp_routine,
            corr_crit,
            cx,
            cy,
            ss_size,
            max_iter,
            precision,
            threshold,
            init_p,
            s_f_norm,
            s_dx,
            s_dy,
            s_g,
            &res_u,
            &res_v,
            &res_cost,
            &res_ftol,
            &res_xtol,
            &res_iter,
            &res_conv,
            &res_valid,
            res_p
        );
    }

    if (threadIdx.x == 0) {
        out_u[ss] = res_u;
        out_v[ss] = res_v;
        out_cost[ss] = res_cost;
        out_ftol[ss] = res_ftol;
        out_xtol[ss] = res_xtol;
        out_iter[ss] = res_iter;
        out_converged[ss] = res_conv;
        out_valid[ss] = res_valid;
        for (int kk = 0; kk < N; ++kk) out_p[N * ss + kk] = res_p[kk];
        if (!res_valid && failed_list != nullptr && failed_count != nullptr) {
            const uint32_t pos = atomicAdd(failed_count, 1u);
            failed_list[pos] = static_cast<uint32_t>(ss);
        }
    }
}

template <typename InterpT, typename SolverT>
__global__ void buildRepairWaveKernel(
    const uint32_t* __restrict__ failed_list,
    uint32_t failed_count,
    const InterpT* __restrict__ coords,
    const uint8_t* __restrict__ active_ss,
    const uint8_t* __restrict__ neigh_count,
    const int32_t* __restrict__ neigh,
    const uint8_t* __restrict__ valid_match,
    const SolverT* __restrict__ cost,
    const SolverT* __restrict__ u_arr,
    const SolverT* __restrict__ v_arr,
    uint8_t* __restrict__ tried_mask,
    int px_hori,
    int px_vert,
    int ss_size,
    int out_of_frame_policy,
    uint32_t* __restrict__ wave_ss,
    uint32_t* __restrict__ wave_nb,
    uint32_t* __restrict__ wave_len
) {
    using T = SolverT;
    const uint32_t fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= failed_count) return;
    const uint32_t ss = failed_list[fi];
    if (!active_ss[ss] || valid_match[ss] || tried_mask[ss]) return;
    const uint8_t nc = neigh_count[ss];
    int32_t best_nb = -1;
    T best_cost = static_cast<T>(-1e30);
    for (uint8_t ni = 0; ni < nc; ++ni) {
        const int32_t nb = neigh[4 * ss + ni];
        if (nb >= 0 && valid_match[nb]) {
            const T c = cost[nb];
            if (best_nb < 0 || c > best_cost) {
                best_cost = c;
                best_nb = nb;
            }
        }
    }
    if (best_nb >= 0) {
        tried_mask[ss] = 1;
        const T half = static_cast<T>(ss_size / 2);
        if (isOutOfFrameDevice<T>(
                out_of_frame_policy,
                static_cast<T>(coords[2 * ss]),
                static_cast<T>(coords[2 * ss + 1]),
                u_arr[best_nb],
                v_arr[best_nb],
                half,
                half,
                static_cast<T>(px_hori),
                static_cast<T>(px_vert)
            )) {
            return;
        }
        const uint32_t pos = atomicAdd(wave_len, 1u);
        wave_ss[pos] = ss;
        wave_nb[pos] = static_cast<uint32_t>(best_nb);
    }
}

template <typename InterpT, typename SolverT, int N>
__global__ void sparseRepairIcgnKernel(
    const InterpT* __restrict__ coeff_ref,
    const InterpT* __restrict__ coeff_def,
    int px_hori,
    int px_vert,
    int interp_routine,
    int corr_crit,
    int optimizer_kind,
    const InterpT* __restrict__ coords,
    const uint32_t* __restrict__ wave_ss,
    const uint32_t* __restrict__ wave_nb,
    uint32_t wave_len,
    int ss_size,
    int max_iter,
    SolverT precision,
    SolverT threshold,
    SolverT* __restrict__ out_u,
    SolverT* __restrict__ out_v,
    SolverT* __restrict__ out_cost,
    SolverT* __restrict__ out_ftol,
    SolverT* __restrict__ out_xtol,
    int32_t* __restrict__ out_iter,
    uint8_t* __restrict__ out_converged,
    uint8_t* __restrict__ out_valid,
    SolverT* __restrict__ out_p,
    uint32_t* __restrict__ recovered_count
) {
    using T = SolverT;
    const uint32_t wi = blockIdx.x;
    if (wi >= wave_len) return;

    extern __shared__ unsigned char s_raw[];
    const int num_px = ss_size * ss_size;
    T* s_f_norm = reinterpret_cast<T*>(s_raw);
    T* s_dx = s_f_norm + num_px;
    T* s_dy = s_dx + num_px;
    T* s_g = s_dy + num_px;

    const uint32_t ss = wave_ss[wi];
    const uint32_t nb = wave_nb[wi];
    const T cx = static_cast<T>(coords[2 * ss]);
    const T cy = static_cast<T>(coords[2 * ss + 1]);

    T init_p[N];
    for (int kk = 0; kk < N; ++kk) init_p[kk] = out_p[N * nb + kk];

    T res_u = 0;
    T res_v = 0;
    T res_cost = 0;
    T res_ftol = 0;
    T res_xtol = 0;
    int32_t res_iter = 0;
    uint8_t res_conv = 0;
    uint8_t res_valid = 0;
    T res_p[N];

    if (optimizer_kind == FELIX_OPT_FALM) {
        solveFalmWorkgroup<InterpT, SolverT, N>(
            coeff_ref,
            coeff_def,
            px_hori,
            px_vert,
            interp_routine,
            corr_crit,
            cx,
            cy,
            ss_size,
            max_iter,
            precision,
            threshold,
            init_p,
            s_f_norm,
            s_dx,
            s_dy,
            s_g,
            &res_u,
            &res_v,
            &res_cost,
            &res_ftol,
            &res_xtol,
            &res_iter,
            &res_conv,
            &res_valid,
            res_p
        );
    } else {
        solveIcgnWorkgroup<InterpT, SolverT, N>(
            coeff_ref,
            coeff_def,
            px_hori,
            px_vert,
            interp_routine,
            corr_crit,
            cx,
            cy,
            ss_size,
            max_iter,
            precision,
            threshold,
            init_p,
            s_f_norm,
            s_dx,
            s_dy,
            s_g,
            &res_u,
            &res_v,
            &res_cost,
            &res_ftol,
            &res_xtol,
            &res_iter,
            &res_conv,
            &res_valid,
            res_p
        );
    }

    if (threadIdx.x == 0 && res_valid) {
        out_u[ss] = res_u;
        out_v[ss] = res_v;
        out_cost[ss] = res_cost;
        out_ftol[ss] = res_ftol;
        out_xtol[ss] = res_xtol;
        out_iter[ss] = res_iter;
        out_converged[ss] = res_conv;
        out_valid[ss] = res_valid;
        for (int kk = 0; kk < N; ++kk) out_p[N * ss + kk] = res_p[kk];
        if (recovered_count != nullptr) {
            (void)atomicAdd(recovered_count, 1u);
        }
    }
}

}  // namespace felix_hip

#endif  // FELIX_HIP_ICGN_HPP
