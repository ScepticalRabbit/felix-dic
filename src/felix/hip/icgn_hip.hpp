#ifndef FELIX_HIP_ICGN_HPP
#define FELIX_HIP_ICGN_HPP

#include "bspline_hip.hpp"
#include "felix_hip.h"
#include "multiwindow_hip.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace felix_hip {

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

template <typename T>
__device__ __forceinline__ bool factorCholesky6(const T A[6][6], T L[6][6]) {
    for (int rr = 0; rr < 6; ++rr) {
        for (int cc = 0; cc < 6; ++cc) {
            L[rr][cc] = static_cast<T>(0.0);
        }
    }
    const T pivot_eps = (sizeof(T) == sizeof(float))
        ? static_cast<T>(1e-12)
        : static_cast<T>(1e-18);
    for (int ii = 0; ii < 6; ++ii) {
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

template <typename T>
__device__ __forceinline__ void solveCholesky6(const T L[6][6], const T b[6], T x[6]) {
    T y[6];
    for (int ii = 0; ii < 6; ++ii) {
        T sum = b[ii];
        for (int kk = 0; kk < ii; ++kk) {
            sum -= L[ii][kk] * y[kk];
        }
        y[ii] = sum / L[ii][ii];
    }
    for (int ii = 5; ii >= 0; --ii) {
        T sum = y[ii];
        for (int kk = ii + 1; kk < 6; ++kk) {
            sum -= L[kk][ii] * x[kk];
        }
        x[ii] = sum / L[ii][ii];
    }
}

template <typename T>
__device__ __forceinline__ bool solveLu6(const T A_in[6][6], const T b_in[6], T x[6]) {
    T A[6][6];
    T b[6];
    for (int rr = 0; rr < 6; ++rr) {
        b[rr] = b_in[rr];
        for (int cc = 0; cc < 6; ++cc) {
            A[rr][cc] = A_in[rr][cc];
        }
    }
    const T pivot_eps = (sizeof(T) == sizeof(float))
        ? static_cast<T>(1e-12)
        : static_cast<T>(1e-18);
    for (int col = 0; col < 6; ++col) {
        int piv = col;
        T max_v = fabs(A[col][col]);
        for (int row = col + 1; row < 6; ++row) {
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
            for (int cc = col; cc < 6; ++cc) {
                const T tmp = A[col][cc];
                A[col][cc] = A[piv][cc];
                A[piv][cc] = tmp;
            }
            const T tb = b[col];
            b[col] = b[piv];
            b[piv] = tb;
        }
        const T inv_diag = static_cast<T>(1.0) / A[col][col];
        for (int row = col + 1; row < 6; ++row) {
            const T factor = A[row][col] * inv_diag;
            for (int cc = col + 1; cc < 6; ++cc) {
                A[row][cc] -= factor * A[col][cc];
            }
            b[row] -= factor * b[col];
        }
    }
    for (int row = 5; row >= 0; --row) {
        T sum = b[row];
        for (int cc = row + 1; cc < 6; ++cc) {
            sum -= A[row][cc] * x[cc];
        }
        x[row] = sum / A[row][row];
    }
    return true;
}

template <typename T>
__device__ __forceinline__ bool composeInverseAffine(
    const T params[6],
    const T delta_p[6],
    T out[6]
) {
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
        for (int kk = 0; kk < 6; ++kk) {
            out[kk] = params[kk];
        }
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
}

template <typename InterpT, typename SolverT>
__device__ __forceinline__ bool evalZnssdCostCollaborative(
    const InterpT* __restrict__ coeff_def,
    int px_hori,
    int px_vert,
    SolverT cx,
    SolverT cy,
    int ss_size,
    const SolverT params[6],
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
    for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
        const int yy = idx / ss_size;
        const int xx = idx - yy * ss_size;
        const SolverT lx = static_cast<SolverT>(xx) - half;
        const SolverT ly = static_cast<SolverT>(yy) - half;
        const SolverT wx = params[0] + (static_cast<SolverT>(1.0) + params[2]) * lx + params[3] * ly;
        const SolverT wy = params[1] + params[4] * lx + (static_cast<SolverT>(1.0) + params[5]) * ly;
        const SolverT gv = static_cast<SolverT>(evalBspline<InterpT>(
            coeff_def,
            px_hori,
            px_vert,
            static_cast<InterpT>(cx + wx),
            static_cast<InterpT>(cy + wy)
        ));
        s_g[idx] = gv;
        local_sum += gv;
    }
    const SolverT mean_def = blockReduceSum<SolverT>(local_sum, s_reduce) / static_cast<SolverT>(num_px);

    SolverT local_sq = static_cast<SolverT>(0.0);
    for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
        const SolverT diff = s_g[idx] - mean_def;
        local_sq += diff * diff;
    }
    const SolverT norm_def = sqrt(blockReduceSum<SolverT>(local_sq, s_reduce));

    *mean_def_out = mean_def;
    *norm_def_out = norm_def;

    if (norm_def <= static_cast<SolverT>(1e-12) || !isfinite(norm_def)) {
        *cost_out = static_cast<SolverT>(2.0);
        return false;
    }

    const SolverT inv_norm_def = static_cast<SolverT>(1.0) / norm_def;
    SolverT local_cost = static_cast<SolverT>(0.0);
    for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
        const SolverT def_v = (s_g[idx] - mean_def) * inv_norm_def;
        const SolverT resid = def_v - s_f_norm[idx];
        local_cost += resid * resid;
    }
    const SolverT cost = blockReduceSum<SolverT>(local_cost, s_reduce);
    *cost_out = cost;
    return isfinite(cost);
}

template <typename InterpT, typename SolverT>
__device__ __forceinline__ void solveAffineZnssdWorkgroup(
    const InterpT* __restrict__ coeff_ref,
    const InterpT* __restrict__ coeff_def,
    int px_hori,
    int px_vert,
    SolverT cx,
    SolverT cy,
    int ss_size,
    int max_iter,
    SolverT precision,
    SolverT threshold,
    const SolverT init_params[6],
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
    SolverT out_p[6]
) {
    using T = SolverT;
    __shared__ T s_reduce[32];
    __shared__ T s_hess[6][6];
    __shared__ T s_chol[6][6];
    __shared__ T s_params[6];
    __shared__ T s_delta_p[6];
    __shared__ T s_trial_p[6];
    __shared__ T s_grad[6];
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

    if (threadIdx.x < 6) {
        s_params[threadIdx.x] = init_params[threadIdx.x];
    }
    __syncthreads();

    // Sample reference subset values and gradients once into LDS.
    T local_sum_f = static_cast<T>(0.0);
    for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
        const int yy = idx / ss_size;
        const int xx = idx - yy * ss_size;
        const T lx = static_cast<T>(xx) - half;
        const T ly = static_cast<T>(yy) - half;
        InterpT fv_i = static_cast<InterpT>(0.0);
        InterpT dx_i = static_cast<InterpT>(0.0);
        InterpT dy_i = static_cast<InterpT>(0.0);
        evalBsplineAndDerivs<InterpT>(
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
    }
    const T sum_f = blockReduceSum<T>(local_sum_f, s_reduce);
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
            for (int kk = 0; kk < 6; ++kk) {
                out_p[kk] = static_cast<T>(0.0);
            }
        }
        return;
    }

    const T mean_ref = sum_f / static_cast<T>(num_px);
    T local_sq_f = static_cast<T>(0.0);
    for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
        const T diff = s_f_norm[idx] - mean_ref;
        local_sq_f += diff * diff;
    }
    const T norm_ref = sqrt(blockReduceSum<T>(local_sq_f, s_reduce));

    if (norm_ref <= static_cast<T>(1e-12) || !isfinite(norm_ref)) {
        if (threadIdx.x == 0) {
            *out_u = s_params[0];
            *out_v = s_params[1];
            *out_cost = static_cast<T>(0.0);
            *out_ftol = static_cast<T>(0.0);
            *out_xtol = static_cast<T>(0.0);
            *out_iter = 0;
            *out_converged = 0;
            *out_valid = 0;
            for (int kk = 0; kk < 6; ++kk) {
                out_p[kk] = s_params[kk];
            }
        }
        return;
    }

    const T inv_norm_ref = static_cast<T>(1.0) / norm_ref;

    // Normalize reference and accumulate 21 upper-triangular Hessian terms.
    T h_loc[21];
    for (int kk = 0; kk < 21; ++kk) {
        h_loc[kk] = static_cast<T>(0.0);
    }

    for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
        const int yy = idx / ss_size;
        const int xx = idx - yy * ss_size;
        const T lx = static_cast<T>(xx) - half;
        const T ly = static_cast<T>(yy) - half;

        s_f_norm[idx] = (s_f_norm[idx] - mean_ref) * inv_norm_ref;
        const T sdx = s_dx[idx] * inv_norm_ref;
        const T sdy = s_dy[idx] * inv_norm_ref;
        s_dx[idx] = sdx;
        s_dy[idx] = sdy;

        const T sd[6] = {
            sdx,
            sdy,
            sdx * lx,
            sdx * ly,
            sdy * lx,
            sdy * ly,
        };
        int h_idx = 0;
        for (int rr = 0; rr < 6; ++rr) {
            for (int cc = rr; cc < 6; ++cc) {
                h_loc[h_idx++] += sd[rr] * sd[cc];
            }
        }
    }

    int h_idx = 0;
    for (int rr = 0; rr < 6; ++rr) {
        for (int cc = rr; cc < 6; ++cc) {
            const T val = blockReduceSum<T>(h_loc[h_idx++], s_reduce);
            if (threadIdx.x == 0) {
                s_hess[rr][cc] = val;
                s_hess[cc][rr] = val;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const bool chol_ok = factorCholesky6<T>(s_hess, s_chol);
        s_use_chol = chol_ok ? 1 : 0;
        if (chol_ok) {
            s_hess_valid = 1;
        } else {
            T dummy_b[6] = { 0, 0, 0, 0, 0, 0 };
            T dummy_x[6];
            s_hess_valid = solveLu6<T>(s_hess, dummy_b, dummy_x) ? 1 : 0;
        }
        s_iter = 0;
        s_ftol = static_cast<T>(0.0);
        s_xtol = static_cast<T>(0.0);
        s_converged = 0;
        s_cost = static_cast<T>(0.0);
        s_stop = 0;
    }
    __syncthreads();

    // IC-GN main loop.
    for (int it = 0; it < max_iter && s_hess_valid && !s_stop; ++it) {
        T mean_def = static_cast<T>(0.0);
        T norm_def = static_cast<T>(1.0);
        T cur_cost = static_cast<T>(0.0);
        const bool cur_valid = evalZnssdCostCollaborative<InterpT, SolverT>(
            coeff_def,
            px_hori,
            px_vert,
            cx,
            cy,
            ss_size,
            s_params,
            s_f_norm,
            s_g,
            s_reduce,
            &mean_def,
            &norm_def,
            &cur_cost
        );
        if (!cur_valid) {
            break;
        }

        // Accumulate 6-element gradient vector.
        const T inv_norm_def = static_cast<T>(1.0) / norm_def;
        T g_loc[6] = { 0, 0, 0, 0, 0, 0 };
        for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
            const int yy = idx / ss_size;
            const int xx = idx - yy * ss_size;
            const T lx = static_cast<T>(xx) - half;
            const T ly = static_cast<T>(yy) - half;
            const T def_v = (s_g[idx] - mean_def) * inv_norm_def;
            const T resid = def_v - s_f_norm[idx];
            const T sdx = s_dx[idx];
            const T sdy = s_dy[idx];
            g_loc[0] += sdx * resid;
            g_loc[1] += sdy * resid;
            g_loc[2] += (sdx * lx) * resid;
            g_loc[3] += (sdx * ly) * resid;
            g_loc[4] += (sdy * lx) * resid;
            g_loc[5] += (sdy * ly) * resid;
        }
        for (int kk = 0; kk < 6; ++kk) {
            const T gv = blockReduceSum<T>(g_loc[kk], s_reduce);
            if (threadIdx.x == 0) {
                s_grad[kk] = gv;
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            if (s_use_chol) {
                solveCholesky6<T>(s_chol, s_grad, s_delta_p);
            } else {
                if (!solveLu6<T>(s_hess, s_grad, s_delta_p)) {
                    for (int kk = 0; kk < 6; ++kk) {
                        s_delta_p[kk] = static_cast<T>(0.0);
                    }
                }
            }
            s_backtrack_done = composeInverseAffine<T>(s_params, s_delta_p, s_trial_p) ? 1 : 0;
        }
        __syncthreads();

        T trial_mean = static_cast<T>(0.0);
        T trial_norm = static_cast<T>(1.0);
        T trial_cost = static_cast<T>(2.0);
        bool trial_valid = (s_backtrack_done != 0) && evalZnssdCostCollaborative<InterpT, SolverT>(
            coeff_def,
            px_hori,
            px_vert,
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
            if (trial_valid && trial_cost <= cur_cost) {
                break;
            }
            if (threadIdx.x == 0) {
                for (int kk = 0; kk < 6; ++kk) {
                    s_delta_p[kk] *= static_cast<T>(0.5);
                }
                s_backtrack_done =
                    composeInverseAffine<T>(s_params, s_delta_p, s_trial_p) ? 1 : 0;
            }
            __syncthreads();
            trial_valid = (s_backtrack_done != 0) && evalZnssdCostCollaborative<InterpT, SolverT>(
                coeff_def,
                px_hori,
                px_vert,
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
                for (int kk = 0; kk < 6; ++kk) {
                    s_trial_p[kk] = s_params[kk];
                    s_delta_p[kk] = static_cast<T>(0.0);
                }
                trial_cost = cur_cost;
            }
            T dp_sq = static_cast<T>(0.0);
            T p_sq = static_cast<T>(0.0);
            for (int kk = 0; kk < 6; ++kk) {
                dp_sq += s_delta_p[kk] * s_delta_p[kk];
                p_sq += s_params[kk] * s_params[kk];
            }
            const T eps_tol = static_cast<T>(1e-10);
            s_xtol = sqrt(dp_sq) / (sqrt(p_sq) + eps_tol);
            s_ftol = fabs(trial_cost - cur_cost) / (fabs(cur_cost) + eps_tol);
            for (int kk = 0; kk < 6; ++kk) {
                s_params[kk] = s_trial_p[kk];
            }
            s_cost = trial_cost;
            s_iter = it + 1;
            const bool conv = (s_xtol < precision) && (s_ftol < precision);
            s_converged = conv ? 1 : 0;
            if (conv) {
                s_stop = 1;
            }
        }
        __syncthreads();
    }

    // Re-evaluate s_g at final s_params for exact ZNCC computation.
    T final_mean = static_cast<T>(0.0);
    T final_norm = static_cast<T>(1.0);
    T final_cost_znssd = static_cast<T>(0.0);
    const bool final_ok = evalZnssdCostCollaborative<InterpT, SolverT>(
        coeff_def,
        px_hori,
        px_vert,
        cx,
        cy,
        ss_size,
        s_params,
        s_f_norm,
        s_g,
        s_reduce,
        &final_mean,
        &final_norm,
        &final_cost_znssd
    );

    T local_dot = static_cast<T>(0.0);
    if (final_ok) {
        const T inv_fn = static_cast<T>(1.0) / final_norm;
        for (int idx = static_cast<int>(threadIdx.x); idx < num_px; idx += static_cast<int>(blockDim.x)) {
            local_dot += s_f_norm[idx] * ((s_g[idx] - final_mean) * inv_fn);
        }
    }
    const T zncc_val = final_ok ? blockReduceSum<T>(local_dot, s_reduce) : static_cast<T>(0.0);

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
        for (int kk = 0; kk < 6; ++kk) {
            out_p[kk] = s_params[kk];
        }
    }
}

template <typename InterpT, typename SolverT>
__global__ void rasterIcgnKernel(
    const InterpT* __restrict__ coeff_ref,
    const InterpT* __restrict__ coeff_def,
    int px_hori,
    int px_vert,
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
    if (ss >= num_ss) {
        return;
    }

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
            for (int kk = 0; kk < 6; ++kk) {
                out_p[6 * ss + kk] = static_cast<T>(0.0);
            }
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
            for (int kk = 0; kk < 6; ++kk) {
                out_p[6 * ss + kk] = static_cast<T>(0.0);
            }
            if (failed_list != nullptr && failed_count != nullptr) {
                const uint32_t pos = atomicAdd(failed_count, 1u);
                failed_list[pos] = static_cast<uint32_t>(ss);
            }
        }
        return;
    }

    const T init_p[6] = { iu, iv, 0, 0, 0, 0 };
    T res_u = 0;
    T res_v = 0;
    T res_cost = 0;
    T res_ftol = 0;
    T res_xtol = 0;
    int32_t res_iter = 0;
    uint8_t res_conv = 0;
    uint8_t res_valid = 0;
    T res_p[6];

    solveAffineZnssdWorkgroup<InterpT, SolverT>(
        coeff_ref,
        coeff_def,
        px_hori,
        px_vert,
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

    if (threadIdx.x == 0) {
        out_u[ss] = res_u;
        out_v[ss] = res_v;
        out_cost[ss] = res_cost;
        out_ftol[ss] = res_ftol;
        out_xtol[ss] = res_xtol;
        out_iter[ss] = res_iter;
        out_converged[ss] = res_conv;
        out_valid[ss] = res_valid;
        for (int kk = 0; kk < 6; ++kk) {
            out_p[6 * ss + kk] = res_p[kk];
        }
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
    if (fi >= failed_count) {
        return;
    }
    const uint32_t ss = failed_list[fi];
    if (!active_ss[ss] || valid_match[ss] || tried_mask[ss]) {
        return;
    }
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

template <typename InterpT, typename SolverT>
__global__ void sparseRepairIcgnKernel(
    const InterpT* __restrict__ coeff_ref,
    const InterpT* __restrict__ coeff_def,
    int px_hori,
    int px_vert,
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
    if (wi >= wave_len) {
        return;
    }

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
    T init_p[6];
    for (int kk = 0; kk < 6; ++kk) {
        init_p[kk] = out_p[6 * nb + kk];
    }
    init_p[0] = out_u[nb];
    init_p[1] = out_v[nb];

    T res_u = 0;
    T res_v = 0;
    T res_cost = 0;
    T res_ftol = 0;
    T res_xtol = 0;
    int32_t res_iter = 0;
    uint8_t res_conv = 0;
    uint8_t res_valid = 0;
    T res_p[6];

    solveAffineZnssdWorkgroup<InterpT, SolverT>(
        coeff_ref,
        coeff_def,
        px_hori,
        px_vert,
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

    if (threadIdx.x == 0 && res_valid) {
        out_u[ss] = res_u;
        out_v[ss] = res_v;
        out_cost[ss] = res_cost;
        out_ftol[ss] = res_ftol;
        out_xtol[ss] = res_xtol;
        out_iter[ss] = res_iter;
        out_converged[ss] = res_conv;
        out_valid[ss] = 1;
        for (int kk = 0; kk < 6; ++kk) {
            out_p[6 * ss + kk] = res_p[kk];
        }
        atomicAdd(recovered_count, 1u);
    }
}

}  // namespace felix_hip

#endif  // FELIX_HIP_ICGN_HPP
