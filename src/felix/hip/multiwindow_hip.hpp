#ifndef FELIX_HIP_MULTIWINDOW_HPP
#define FELIX_HIP_MULTIWINDOW_HPP

#include "bspline_hip.hpp"
#include "hermite_hip.hpp"
#include "felix_hip.h"

#include <hip/hip_runtime.h>
#include <hipfft/hipfft.h>

#include <cmath>
#include <time.h>

static inline double felixHostNowMs() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1e3 +
        static_cast<double>(ts.tv_nsec) * 1e-6;
}
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace felix_hip {

template <typename T>
struct HipFftTraits;

template <>
struct HipFftTraits<float> {
    using Complex = hipfftComplex;
    static constexpr hipfftType kR2C = HIPFFT_R2C;
    static constexpr hipfftType kC2R = HIPFFT_C2R;
    static hipfftResult execR2C(hipfftHandle plan, float* in, Complex* out) {
        return hipfftExecR2C(plan, in, out);
    }
    static hipfftResult execC2R(hipfftHandle plan, Complex* in, float* out) {
        return hipfftExecC2R(plan, in, out);
    }
};

template <>
struct HipFftTraits<double> {
    using Complex = hipfftDoubleComplex;
    static constexpr hipfftType kR2C = HIPFFT_D2Z;
    static constexpr hipfftType kC2R = HIPFFT_Z2D;
    static hipfftResult execR2C(hipfftHandle plan, double* in, Complex* out) {
        return hipfftExecD2Z(plan, in, out);
    }
    static hipfftResult execC2R(hipfftHandle plan, Complex* in, double* out) {
        return hipfftExecZ2D(plan, in, out);
    }
};

template <typename T>
__device__ __forceinline__ T warpReduceSum(T val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down(val, offset);
    }
    return val;
}

template <typename T>
__device__ __forceinline__ T blockReduceSum(T val, T* shared_buf) {
    const int lane = static_cast<int>(threadIdx.x) % warpSize;
    const int warp_id = static_cast<int>(threadIdx.x) / warpSize;
    const int num_warps = (static_cast<int>(blockDim.x) + warpSize - 1) / warpSize;

    val = warpReduceSum<T>(val);
    if (lane == 0) {
        shared_buf[warp_id] = val;
    }
    __syncthreads();

    T total = static_cast<T>(0.0);
    if (warp_id == 0) {
        total = (lane < num_warps) ? shared_buf[lane] : static_cast<T>(0.0);
        total = warpReduceSum<T>(total);
        if (lane == 0) {
            shared_buf[0] = total;
        }
    }
    __syncthreads();
    const T result = shared_buf[0];
    __syncthreads();
    return result;
}

template <typename T>
__device__ __forceinline__ void blockReduceMaxIdx(
    T val,
    int idx,
    T* shared_vals,
    int* shared_idxs,
    T* out_val,
    int* out_idx
) {
    const int lane = static_cast<int>(threadIdx.x) % warpSize;
    const int warp_id = static_cast<int>(threadIdx.x) / warpSize;
    const int num_warps = (static_cast<int>(blockDim.x) + warpSize - 1) / warpSize;

    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        const T other_val = __shfl_down(val, offset);
        const int other_idx = __shfl_down(idx, offset);
        if (other_val > val || (other_val == val && other_idx < idx)) {
            val = other_val;
            idx = other_idx;
        }
    }
    if (lane == 0) {
        shared_vals[warp_id] = val;
        shared_idxs[warp_id] = idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        T best_v = (lane < num_warps) ? shared_vals[lane] : static_cast<T>(-1e30);
        int best_i = (lane < num_warps) ? shared_idxs[lane] : 0;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            const T ov = __shfl_down(best_v, offset);
            const int oi = __shfl_down(best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            shared_vals[0] = best_v;
            shared_idxs[0] = best_i;
        }
    }
    __syncthreads();
    *out_val = shared_vals[0];
    *out_idx = shared_idxs[0];
    __syncthreads();
}

template <typename T, typename FftT = T>
__global__ void mwExtractAndNormKernel(
    const T* __restrict__ coeff_ref,
    const T* __restrict__ coeff_def,
    int px_hori,
    int px_vert,
    int interp_routine,
    const T* __restrict__ coords,
    const uint8_t* __restrict__ active_ss,
    const uint8_t* __restrict__ seed_count,
    const int32_t* __restrict__ seed_idx,
    const T* __restrict__ prev_coords,
    const T* __restrict__ prev_u,
    const T* __restrict__ prev_v,
    int has_prev,
    size_t chunk_start,
    size_t chunk_count,
    int ss_size,
    int search_area,
    FftT* __restrict__ buf_ref,
    FftT* __restrict__ buf_def,
    T* __restrict__ chunk_prev_u,
    T* __restrict__ chunk_prev_v,
    uint8_t* __restrict__ chunk_valid
) {
    const size_t local_ss = static_cast<size_t>(blockIdx.x);
    if (local_ss >= chunk_count) {
        return;
    }
    const size_t ss = chunk_start + local_ss;
    const size_t win_px = static_cast<size_t>(search_area) * static_cast<size_t>(search_area);
    FftT* my_ref = buf_ref + local_ss * win_px;
    FftT* my_def = buf_def + local_ss * win_px;

    if (!active_ss[ss]) {
        for (size_t idx = threadIdx.x; idx < win_px; idx += blockDim.x) {
            my_ref[idx] = static_cast<T>(0.0);
            my_def[idx] = static_cast<T>(0.0);
        }
        if (threadIdx.x == 0) {
            chunk_prev_u[local_ss] = static_cast<T>(0.0);
            chunk_prev_v[local_ss] = static_cast<T>(0.0);
            chunk_valid[local_ss] = 0;
        }
        return;
    }

    __shared__ T s_reduce[32];
    __shared__ T s_prev_u;
    __shared__ T s_prev_v;

    const T cx = coords[2 * ss];
    const T cy = coords[2 * ss + 1];

    if (threadIdx.x == 0) {
        T pu = static_cast<T>(0.0);
        T pv = static_cast<T>(0.0);
        if (has_prev && seed_count != nullptr) {
            const uint8_t sc = seed_count[ss];
            if (sc > 0) {
                const T eps = static_cast<T>(10.0);
                T w_sum_x = static_cast<T>(0.0);
                T w_sum_y = static_cast<T>(0.0);
                T w_tot = static_cast<T>(0.0);
                for (uint8_t jj = 0; jj < sc; ++jj) {
                    const int32_t nidx = seed_idx[4 * ss + jj];
                    const T dx = cx - prev_coords[2 * nidx];
                    const T dy = cy - prev_coords[2 * nidx + 1];
                    const T w = static_cast<T>(1.0) / (dx * dx + dy * dy + eps);
                    w_sum_x += prev_u[nidx] * w;
                    w_sum_y += prev_v[nidx] * w;
                    w_tot += w;
                }
                if (w_tot > static_cast<T>(0.0) && isfinite(w_tot)) {
                    pu = w_sum_x / w_tot;
                    pv = w_sum_y / w_tot;
                }
            }
        }
        s_prev_u = pu;
        s_prev_v = pv;
        chunk_prev_u[local_ss] = pu;
        chunk_prev_v[local_ss] = pv;
    }
    __syncthreads();

    const T pu = s_prev_u;
    const T pv = s_prev_v;

    const T win_half = static_cast<T>(search_area - 1) * static_cast<T>(0.5);
    const T ss_half = static_cast<T>(ss_size - 1) * static_cast<T>(0.5);
    const T win_origin = win_half - ss_half;
    const T def_origin_x = cx - win_half + pu;
    const T def_origin_y = cy - win_half + pv;

    // Zero ref window and sample def window across all search_area x search_area pixels.
    for (size_t idx = threadIdx.x; idx < win_px; idx += blockDim.x) {
        const int yy = static_cast<int>(idx) / search_area;
        const int xx = static_cast<int>(idx) - yy * search_area;
        my_ref[idx] = static_cast<T>(0.0);
        my_def[idx] = evalInterp<T>(
            interp_routine,
            coeff_def,
            px_hori,
            px_vert,
            def_origin_x + static_cast<T>(xx),
            def_origin_y + static_cast<T>(yy)
        );
    }
    __syncthreads();

    // Sample centered ss_size x ss_size template into my_ref.
    const size_t ss_px = static_cast<size_t>(ss_size) * static_cast<size_t>(ss_size);
    for (size_t idx = threadIdx.x; idx < ss_px; idx += blockDim.x) {
        const int rr = static_cast<int>(idx) / ss_size;
        const int cc = static_cast<int>(idx) - rr * ss_size;
        const T px_x = (cx - ss_half) + static_cast<T>(cc);
        const T px_y = (cy - ss_half) + static_cast<T>(rr);
        const int ipx_x = static_cast<int>(llround(static_cast<double>(px_x)));
        const int ipx_y = static_cast<int>(llround(static_cast<double>(px_y)));
        const int tx = static_cast<int>(llround(static_cast<double>(win_origin + static_cast<T>(cc))));
        const int ty = static_cast<int>(llround(static_cast<double>(win_origin + static_cast<T>(rr))));
        const size_t idx_win = static_cast<size_t>(ty) * search_area + static_cast<size_t>(tx);
        if (ipx_x >= 0 && ipx_x < px_hori && ipx_y >= 0 && ipx_y < px_vert) {
            my_ref[idx_win] = evalInterp<T>(
                interp_routine,
                coeff_ref,
                px_hori,
                px_vert,
                px_x,
                px_y
            );
        }
    }
    __syncthreads();

    // Compute mean and std_dev of centered patch for both ref and def.
    const int win_half_i = search_area / 2;
    const int ss_half_i = ss_size / 2;
    const int patch_start = win_half_i - ss_half_i;

    T local_sum_ref = static_cast<T>(0.0);
    T local_sum_def = static_cast<T>(0.0);
    for (size_t idx = threadIdx.x; idx < ss_px; idx += blockDim.x) {
        const int rr = static_cast<int>(idx) / ss_size;
        const int cc = static_cast<int>(idx) - rr * ss_size;
        const size_t widx =
            static_cast<size_t>(patch_start + rr) * search_area + static_cast<size_t>(patch_start + cc);
        local_sum_ref += my_ref[widx];
        local_sum_def += my_def[widx];
    }
    const T inv_ss_px = static_cast<T>(1.0) / static_cast<T>(ss_px);
    const T mean_ref = blockReduceSum<T>(local_sum_ref, s_reduce) * inv_ss_px;
    const T mean_def = blockReduceSum<T>(local_sum_def, s_reduce) * inv_ss_px;

    T local_var_ref = static_cast<T>(0.0);
    T local_var_def = static_cast<T>(0.0);
    for (size_t idx = threadIdx.x; idx < ss_px; idx += blockDim.x) {
        const int rr = static_cast<int>(idx) / ss_size;
        const int cc = static_cast<int>(idx) - rr * ss_size;
        const size_t widx =
            static_cast<size_t>(patch_start + rr) * search_area + static_cast<size_t>(patch_start + cc);
        const T dr = my_ref[widx] - mean_ref;
        const T dd = my_def[widx] - mean_def;
        local_var_ref += dr * dr;
        local_var_def += dd * dd;
    }
    const T std_ref = sqrt(blockReduceSum<T>(local_var_ref, s_reduce) * inv_ss_px);
    const T std_def = sqrt(blockReduceSum<T>(local_var_def, s_reduce) * inv_ss_px);

    const T min_std = static_cast<T>(1e-10);
    if (std_ref < min_std || std_def < min_std) {
        if (threadIdx.x == 0) {
            chunk_valid[local_ss] = 0;
        }
        return;
    }

    const T inv_std_ref = static_cast<T>(1.0) / std_ref;
    const T inv_std_def = static_cast<T>(1.0) / std_def;

    for (size_t idx = threadIdx.x; idx < ss_px; idx += blockDim.x) {
        const int rr = static_cast<int>(idx) / ss_size;
        const int cc = static_cast<int>(idx) - rr * ss_size;
        const size_t widx =
            static_cast<size_t>(patch_start + rr) * search_area + static_cast<size_t>(patch_start + cc);
        my_ref[widx] = static_cast<FftT>((static_cast<T>(my_ref[widx]) - mean_ref) * inv_std_ref);
    }
    for (size_t idx = threadIdx.x; idx < win_px; idx += blockDim.x) {
        my_def[idx] = static_cast<FftT>((static_cast<T>(my_def[idx]) - mean_def) * inv_std_def);
    }
    if (threadIdx.x == 0) {
        chunk_valid[local_ss] = 1;
    }
}

template <typename ComplexT>
__global__ void mwConjMulKernel(
    const ComplexT* __restrict__ freq_ref,
    ComplexT* __restrict__ freq_def,
    size_t total_complex
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_complex) {
        return;
    }
    const ComplexT r = freq_ref[idx];
    const ComplexT d = freq_def[idx];
    ComplexT out;
    out.x = r.x * d.x + r.y * d.y;
    out.y = r.x * d.y - r.y * d.x;
    freq_def[idx] = out;
}

template <typename T, typename FftT = T>
__global__ void mwPeakSubpxKernel(
    const FftT* __restrict__ cross_corr,
    const T* __restrict__ chunk_prev_u,
    const T* __restrict__ chunk_prev_v,
    const uint8_t* __restrict__ chunk_valid,
    size_t chunk_start,
    size_t chunk_count,
    int search_area,
    T* __restrict__ out_u,
    T* __restrict__ out_v,
    T* __restrict__ out_peak_amp
) {
    const size_t local_ss = static_cast<size_t>(blockIdx.x);
    if (local_ss >= chunk_count) {
        return;
    }
    const size_t ss = chunk_start + local_ss;
    if (!chunk_valid[local_ss]) {
        if (threadIdx.x == 0) {
            out_u[ss] = chunk_prev_u[local_ss];
            out_v[ss] = chunk_prev_v[local_ss];
            out_peak_amp[ss] = static_cast<T>(0.0);
        }
        return;
    }

    const size_t win_px = static_cast<size_t>(search_area) * static_cast<size_t>(search_area);
    const FftT* cc = cross_corr + local_ss * win_px;

    __shared__ T s_vals[32];
    __shared__ int s_idxs[32];

    T local_max = static_cast<T>(-1e30);
    int local_idx = 0;
    for (size_t idx = threadIdx.x; idx < win_px; idx += blockDim.x) {
        const T v = cc[idx];
        if (v > local_max) {
            local_max = v;
            local_idx = static_cast<int>(idx);
        }
    }

    T max_val = static_cast<T>(0.0);
    int best_idx = 0;
    blockReduceMaxIdx<T>(local_max, local_idx, s_vals, s_idxs, &max_val, &best_idx);

    if (threadIdx.x == 0) {
        const int y0 = best_idx / search_area;
        const int x0 = best_idx - y0 * search_area;

        T z[9];
        int k = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            const int yw = (y0 + dy + search_area) % search_area;
            for (int dx = -1; dx <= 1; ++dx) {
                const int xw = (x0 + dx + search_area) % search_area;
                T v = cc[static_cast<size_t>(yw) * search_area + static_cast<size_t>(xw)];
                if (!(v > static_cast<T>(0.0))) {
                    v = static_cast<T>(1e-6);
                }
                z[k++] = log(v);
            }
        }

        // Exact analytic 3x3 least-squares quadratic fit (matches QuadFitSolver in fourier.zig).
        const T inv6 = static_cast<T>(1.0) / static_cast<T>(6.0);
        const T inv3 = static_cast<T>(1.0) / static_cast<T>(3.0);
        const T a = (z[0] + z[2] + z[3] + z[5] + z[6] + z[8]) * inv6 -
                    (z[1] + z[4] + z[7]) * inv3;
        const T b = (z[0] + z[1] + z[2] + z[6] + z[7] + z[8]) * inv6 -
                    (z[3] + z[4] + z[5]) * inv3;
        const T c = (z[0] - z[2] - z[6] + z[8]) * static_cast<T>(0.25);
        const T d = (-z[0] + z[2] - z[3] + z[5] - z[6] + z[8]) * inv6;
        const T e = (-z[0] - z[1] - z[2] + z[6] + z[7] + z[8]) * inv6;

        T off_x = static_cast<T>(0.0);
        T off_y = static_cast<T>(0.0);
        const T det = static_cast<T>(4.0) * a * b - c * c;
        if (fabs(det) > static_cast<T>(1e-15)) {
            off_x = (static_cast<T>(2.0) * b * (-d) - c * (-e)) / det;
            off_y = (-c * (-d) + static_cast<T>(2.0) * a * (-e)) / det;
        }

        const T sz_f = static_cast<T>(search_area);
        const T half_f = sz_f * static_cast<T>(0.5);
        T peak_x = static_cast<T>(x0) + off_x;
        T peak_y = static_cast<T>(y0) + off_y;
        if (peak_x > half_f) {
            peak_x -= sz_f;
        }
        if (peak_y > half_f) {
            peak_y -= sz_f;
        }

        out_u[ss] = chunk_prev_u[local_ss] + peak_x;
        out_v[ss] = chunk_prev_v[local_ss] + peak_y;
        out_peak_amp[ss] = max_val;
    }
}

template <typename T>
__device__ __forceinline__ T deviceWeightedMedian(T* vals, T* weights, int count) {
    // Insertion sort by val (count <= 49 for radius <= 3).
    for (int ii = 1; ii < count; ++ii) {
        const T key_v = vals[ii];
        const T key_w = weights[ii];
        int jj = ii - 1;
        while (jj >= 0 && vals[jj] > key_v) {
            vals[jj + 1] = vals[jj];
            weights[jj + 1] = weights[jj];
            --jj;
        }
        vals[jj + 1] = key_v;
        weights[jj + 1] = key_w;
    }
    T total_w = static_cast<T>(0.0);
    for (int ii = 0; ii < count; ++ii) {
        total_w += weights[ii];
    }
    T accum = static_cast<T>(0.0);
    const T half_w = static_cast<T>(0.5) * total_w;
    for (int ii = 0; ii < count; ++ii) {
        accum += weights[ii];
        if (accum >= half_w) {
            return vals[ii];
        }
    }
    return vals[count - 1];
}

template <typename T>
__global__ void mwOutlierFilterKernel(
    const T* __restrict__ coords,
    const int32_t* __restrict__ grid_mask,
    int grid_nx,
    int grid_ny,
    int step,
    size_t num_ss,
    const T* __restrict__ in_u,
    const T* __restrict__ in_v,
    const T* __restrict__ peak_amp,
    T log_max_corr,
    T threshold,
    int radius,
    T corr_power,
    T eps,
    T* __restrict__ out_u,
    T* __restrict__ out_v
) {
    const size_t ss = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ss >= num_ss) {
        return;
    }
    out_u[ss] = in_u[ss];
    out_v[ss] = in_v[ss];

    const int ss_x = static_cast<int>(coords[2 * ss]);
    const int ss_y = static_cast<int>(coords[2 * ss + 1]);
    const int idx_x = ss_x / step;
    const int idx_y = ss_y / step;

    const int min_x = (idx_x - radius > 0) ? (idx_x - radius) : 0;
    const int min_y = (idx_y - radius > 0) ? (idx_y - radius) : 0;
    const int max_x = (idx_x + radius + 1 < grid_nx) ? (idx_x + radius + 1) : grid_nx;
    const int max_y = (idx_y + radius + 1 < grid_ny) ? (idx_y + radius + 1) : grid_ny;

    // Supports radius <= 5 (up to 121 neighbours); default radius = 3 (49 neighbours).
    constexpr int MAX_NEIGH = 121;
    T nu[MAX_NEIGH];
    T nv[MAX_NEIGH];
    T nw[MAX_NEIGH];
    T nw_copy[MAX_NEIGH];
    T res_v[MAX_NEIGH];

    const T rad_f = static_cast<T>(radius);
    const T two_rad_sq = static_cast<T>(2.0) * rad_f * rad_f;

    int n_count = 0;
    for (int yy = min_y; yy < max_y; ++yy) {
        for (int xx = min_x; xx < max_x; ++xx) {
            const int32_t nss_idx = grid_mask[static_cast<size_t>(yy) * grid_nx + xx];
            if (nss_idx < 0 || static_cast<size_t>(nss_idx) == ss) {
                continue;
            }
            if (n_count >= MAX_NEIGH) {
                break;
            }
            const T dx = static_cast<T>(xx - idx_x);
            const T dy = static_cast<T>(yy - idx_y);
            const T spatial_w = exp(-(dx * dx + dy * dy) / two_rad_sq);
            T conf_raw = log1p(peak_amp[nss_idx]) / log_max_corr;
            if (conf_raw < static_cast<T>(0.0)) {
                conf_raw = static_cast<T>(0.0);
            } else if (conf_raw > static_cast<T>(1.0)) {
                conf_raw = static_cast<T>(1.0);
            }
            const T corr_w = pow(conf_raw, corr_power);
            const T weight = spatial_w * corr_w;

            nu[n_count] = in_u[nss_idx];
            nv[n_count] = in_v[nss_idx];
            nw[n_count] = weight;
            nw_copy[n_count] = weight;
            ++n_count;
        }
    }

    if (n_count < 5) {
        return;
    }

    const T med_u = deviceWeightedMedian<T>(nu, nw, n_count);
    const T med_v = deviceWeightedMedian<T>(nv, nw_copy, n_count);

    // Note: nu/nv were sorted independently; recompute unsorted residuals directly from grid_mask.
    int r_idx = 0;
    for (int yy = min_y; yy < max_y; ++yy) {
        for (int xx = min_x; xx < max_x; ++xx) {
            const int32_t nss_idx = grid_mask[static_cast<size_t>(yy) * grid_nx + xx];
            if (nss_idx < 0 || static_cast<size_t>(nss_idx) == ss) {
                continue;
            }
            if (r_idx >= n_count) {
                break;
            }
            const T dx = static_cast<T>(xx - idx_x);
            const T dy = static_cast<T>(yy - idx_y);
            const T spatial_w = exp(-(dx * dx + dy * dy) / two_rad_sq);
            T conf_raw = log1p(peak_amp[nss_idx]) / log_max_corr;
            if (conf_raw < static_cast<T>(0.0)) {
                conf_raw = static_cast<T>(0.0);
            } else if (conf_raw > static_cast<T>(1.0)) {
                conf_raw = static_cast<T>(1.0);
            }
            const T weight = spatial_w * pow(conf_raw, corr_power);
            const T du = in_u[nss_idx] - med_u;
            const T dv = in_v[nss_idx] - med_v;
            res_v[r_idx] = sqrt(du * du + dv * dv);
            nw[r_idx] = weight;
            ++r_idx;
        }
    }

    T med_res = deviceWeightedMedian<T>(res_v, nw, n_count);
    if (med_res < eps) {
        med_res = eps;
    }

    const T du0 = in_u[ss] - med_u;
    const T dv0 = in_v[ss] - med_v;
    const T norm_res = sqrt(du0 * du0 + dv0 * dv0) / med_res;

    T self_conf = log1p(peak_amp[ss]) / log_max_corr;
    if (self_conf < static_cast<T>(0.0)) {
        self_conf = static_cast<T>(0.0);
    } else if (self_conf > static_cast<T>(1.0)) {
        self_conf = static_cast<T>(1.0);
    }
    const T adaptive_thresh =
        static_cast<T>(1.5) + self_conf * (threshold - static_cast<T>(1.5));
    if (norm_res > adaptive_thresh) {
        out_u[ss] = med_u;
        out_v[ss] = med_v;
    }
}

template <typename T>
struct DeviceLevelData {
    T* d_coords = nullptr;
    uint8_t* d_active = nullptr;
    int32_t* d_mask = nullptr;
    uint8_t* d_seed_count = nullptr;
    int32_t* d_seed_idx = nullptr;
    T* d_u = nullptr;
    T* d_v = nullptr;
    T* d_peak = nullptr;
    size_t num_ss = 0;

    void freeAll() {
        if (d_coords) (void)hipFree(d_coords);
        if (d_active) (void)hipFree(d_active);
        if (d_mask) (void)hipFree(d_mask);
        if (d_seed_count) (void)hipFree(d_seed_count);
        if (d_seed_idx) (void)hipFree(d_seed_idx);
        if (d_u) (void)hipFree(d_u);
        if (d_v) (void)hipFree(d_v);
        if (d_peak) (void)hipFree(d_peak);
        d_coords = nullptr;
        d_active = nullptr;
        d_mask = nullptr;
        d_seed_count = nullptr;
        d_seed_idx = nullptr;
        d_u = nullptr;
        d_v = nullptr;
        d_peak = nullptr;
    }
};

struct FftPlanCacheEntry {
    int sa = 0;
    size_t batch_cap = 0;
    bool is_f64 = false;
    hipfftHandle plan_r2c = 0;
    hipfftHandle plan_c2r = 0;
};

struct FftPlanCache {
    static constexpr size_t kMaxEntries = 32;
    FftPlanCacheEntry entries[kMaxEntries];
    size_t count = 0;

    // Persistent FFT scratch buffers reused across pyramid levels and frames.
    void* d_buf_ref = nullptr;
    void* d_buf_def = nullptr;
    void* d_freq_ref = nullptr;
    void* d_freq_def = nullptr;
    void* d_chunk_pu = nullptr;
    void* d_chunk_pv = nullptr;
    uint8_t* d_chunk_valid = nullptr;
    size_t buf_cap_bytes = 0;
    size_t freq_cap_bytes = 0;
    size_t chunk_cap_bytes = 0;
    size_t valid_cap_bytes = 0;

    int ensureScratch(
        size_t buf_bytes,
        size_t freq_bytes,
        size_t chunk_bytes,
        size_t valid_bytes
    ) {
        if (buf_bytes > buf_cap_bytes) {
            if (d_buf_def) (void)hipFree(d_buf_def);
            if (d_buf_ref) (void)hipFree(d_buf_ref);
            d_buf_def = nullptr;
            d_buf_ref = nullptr;
            buf_cap_bytes = 0;
            if (hipMalloc(&d_buf_ref, buf_bytes) != hipSuccess ||
                hipMalloc(&d_buf_def, buf_bytes) != hipSuccess) {
                if (d_buf_def) (void)hipFree(d_buf_def);
                if (d_buf_ref) (void)hipFree(d_buf_ref);
                d_buf_def = nullptr;
                d_buf_ref = nullptr;
                return FELIX_HIP_ERR_RUNTIME;
            }
            buf_cap_bytes = buf_bytes;
        }
        if (freq_bytes > freq_cap_bytes) {
            if (d_freq_def) (void)hipFree(d_freq_def);
            if (d_freq_ref) (void)hipFree(d_freq_ref);
            d_freq_def = nullptr;
            d_freq_ref = nullptr;
            freq_cap_bytes = 0;
            if (hipMalloc(&d_freq_ref, freq_bytes) != hipSuccess ||
                hipMalloc(&d_freq_def, freq_bytes) != hipSuccess) {
                if (d_freq_def) (void)hipFree(d_freq_def);
                if (d_freq_ref) (void)hipFree(d_freq_ref);
                d_freq_def = nullptr;
                d_freq_ref = nullptr;
                return FELIX_HIP_ERR_RUNTIME;
            }
            freq_cap_bytes = freq_bytes;
        }
        if (chunk_bytes > chunk_cap_bytes) {
            if (d_chunk_pv) (void)hipFree(d_chunk_pv);
            if (d_chunk_pu) (void)hipFree(d_chunk_pu);
            d_chunk_pv = nullptr;
            d_chunk_pu = nullptr;
            chunk_cap_bytes = 0;
            if (hipMalloc(&d_chunk_pu, chunk_bytes) != hipSuccess ||
                hipMalloc(&d_chunk_pv, chunk_bytes) != hipSuccess) {
                if (d_chunk_pv) (void)hipFree(d_chunk_pv);
                if (d_chunk_pu) (void)hipFree(d_chunk_pu);
                d_chunk_pv = nullptr;
                d_chunk_pu = nullptr;
                return FELIX_HIP_ERR_RUNTIME;
            }
            chunk_cap_bytes = chunk_bytes;
        }
        if (valid_bytes > valid_cap_bytes) {
            if (d_chunk_valid) (void)hipFree(d_chunk_valid);
            d_chunk_valid = nullptr;
            valid_cap_bytes = 0;
            if (hipMalloc(&d_chunk_valid, valid_bytes) != hipSuccess) {
                d_chunk_valid = nullptr;
                return FELIX_HIP_ERR_RUNTIME;
            }
            valid_cap_bytes = valid_bytes;
        }
        return FELIX_HIP_OK;
    }

    bool find(int sa, size_t batch_cap, bool is_f64,
              hipfftHandle* r2c_out, hipfftHandle* c2r_out) const {
        for (size_t ii = 0; ii < count; ++ii) {
            if (entries[ii].sa == sa &&
                entries[ii].batch_cap == batch_cap &&
                entries[ii].is_f64 == is_f64) {
                *r2c_out = entries[ii].plan_r2c;
                *c2r_out = entries[ii].plan_c2r;
                return true;
            }
        }
        return false;
    }

    bool insert(int sa, size_t batch_cap, bool is_f64,
                hipfftHandle plan_r2c, hipfftHandle plan_c2r) {
        if (count >= kMaxEntries) {
            return false;
        }
        entries[count++] = FftPlanCacheEntry{
            sa, batch_cap, is_f64, plan_r2c, plan_c2r,
        };
        return true;
    }

    void clear() {
        for (size_t ii = 0; ii < count; ++ii) {
            (void)hipfftDestroy(entries[ii].plan_c2r);
            (void)hipfftDestroy(entries[ii].plan_r2c);
        }
        count = 0;
        if (d_chunk_valid) (void)hipFree(d_chunk_valid);
        if (d_chunk_pv) (void)hipFree(d_chunk_pv);
        if (d_chunk_pu) (void)hipFree(d_chunk_pu);
        if (d_freq_def) (void)hipFree(d_freq_def);
        if (d_freq_ref) (void)hipFree(d_freq_ref);
        if (d_buf_def) (void)hipFree(d_buf_def);
        if (d_buf_ref) (void)hipFree(d_buf_ref);
        d_chunk_valid = nullptr;
        d_chunk_pv = nullptr;
        d_chunk_pu = nullptr;
        d_freq_def = nullptr;
        d_freq_ref = nullptr;
        d_buf_def = nullptr;
        d_buf_ref = nullptr;
        buf_cap_bytes = 0;
        freq_cap_bytes = 0;
        chunk_cap_bytes = 0;
        valid_cap_bytes = 0;
    }
};

template <typename T>
struct MwLevelHostDesc {
    size_t num_ss;
    int grid_nx;
    int grid_ny;
    int step;
    int ss_size;
    int search_area;
    const T* coords;
    const uint8_t* active_ss;
    const int32_t* mask;
    const uint8_t* seed_count;
    const int32_t* seed_idx;
};

template <typename T, typename FftT>
int runMultiwindowOnDeviceImpl(
    const T* d_coeff_ref,
    const T* d_coeff_def,
    int px_hori,
    int px_vert,
    int interp_routine,
    const MwLevelHostDesc<T>* levels,
    size_t num_levels,
    bool fft_filter,
    T fft_filter_threshold,
    int fft_filter_radius,
    T fft_filter_corr_power,
    T** d_finest_u_out,
    T** d_finest_v_out,
    T** d_finest_coords_out,
    uint8_t** d_finest_active_out,
    double* fft_plan_ms_out = nullptr,
    double* fft_exec_ms_out = nullptr,
    FftPlanCache* plan_cache = nullptr
) {
    using Traits = HipFftTraits<FftT>;
    using Complex = typename Traits::Complex;

    if (num_levels == 0 || levels == nullptr) {
        return FELIX_HIP_ERR_INVALID_ARG;
    }

    DeviceLevelData<T> prev_dev;
    DeviceLevelData<T> curr_dev;
    int status = FELIX_HIP_OK;

    // Limit per-chunk FFT workspace to keep VRAM modest on integrated GPUs.
    constexpr size_t MAX_CHUNK_BYTES = 128ull * 1024ull * 1024ull;

    for (size_t lvl = 0; lvl < num_levels; ++lvl) {
        const MwLevelHostDesc<T>& desc = levels[lvl];
        curr_dev = DeviceLevelData<T>{};
        curr_dev.num_ss = desc.num_ss;

        if (desc.num_ss == 0) {
            prev_dev.freeAll();
            prev_dev = curr_dev;
            continue;
        }

        const size_t mask_len = static_cast<size_t>(desc.grid_nx) * static_cast<size_t>(desc.grid_ny);
        if (hipMalloc(&curr_dev.d_coords, 2 * desc.num_ss * sizeof(T)) != hipSuccess ||
            hipMalloc(&curr_dev.d_active, desc.num_ss * sizeof(uint8_t)) != hipSuccess ||
            hipMalloc(&curr_dev.d_u, desc.num_ss * sizeof(T)) != hipSuccess ||
            hipMalloc(&curr_dev.d_v, desc.num_ss * sizeof(T)) != hipSuccess ||
            hipMalloc(&curr_dev.d_peak, desc.num_ss * sizeof(T)) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
            break;
        }
        if (hipMemcpy(
                curr_dev.d_coords,
                desc.coords,
                2 * desc.num_ss * sizeof(T),
                hipMemcpyHostToDevice
            ) != hipSuccess ||
            hipMemcpy(
                curr_dev.d_active,
                desc.active_ss,
                desc.num_ss * sizeof(uint8_t),
                hipMemcpyHostToDevice
            ) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
            break;
        }

        const bool need_filter = fft_filter && (lvl + 1 < num_levels);
        if (need_filter && mask_len > 0) {
            if (hipMalloc(&curr_dev.d_mask, mask_len * sizeof(int32_t)) != hipSuccess ||
                hipMemcpy(
                    curr_dev.d_mask,
                    desc.mask,
                    mask_len * sizeof(int32_t),
                    hipMemcpyHostToDevice
                ) != hipSuccess) {
                status = FELIX_HIP_ERR_RUNTIME;
                break;
            }
        }
        if (lvl > 0 && desc.seed_count != nullptr && desc.seed_idx != nullptr) {
            if (hipMalloc(&curr_dev.d_seed_count, desc.num_ss * sizeof(uint8_t)) != hipSuccess ||
                hipMalloc(&curr_dev.d_seed_idx, 4 * desc.num_ss * sizeof(int32_t)) != hipSuccess ||
                hipMemcpy(
                    curr_dev.d_seed_count,
                    desc.seed_count,
                    desc.num_ss * sizeof(uint8_t),
                    hipMemcpyHostToDevice
                ) != hipSuccess ||
                hipMemcpy(
                    curr_dev.d_seed_idx,
                    desc.seed_idx,
                    4 * desc.num_ss * sizeof(int32_t),
                    hipMemcpyHostToDevice
                ) != hipSuccess) {
                status = FELIX_HIP_ERR_RUNTIME;
                break;
            }
        }

        const int sa = desc.search_area;
        const size_t win_px = static_cast<size_t>(sa) * static_cast<size_t>(sa);
        const size_t freq_cols = static_cast<size_t>(sa / 2 + 1);
        const size_t freq_px = static_cast<size_t>(sa) * freq_cols;

        const size_t bytes_per_win =
            2 * win_px * sizeof(FftT) + 2 * freq_px * sizeof(Complex);
        size_t max_batch = MAX_CHUNK_BYTES / (bytes_per_win > 0 ? bytes_per_win : 1);
        if (max_batch < 1) {
            max_batch = 1;
        }
        if (max_batch > 65536) {
            max_batch = 65536;
        }
        const size_t batch_cap = (desc.num_ss < max_batch) ? desc.num_ss : max_batch;

        FftT* d_buf_ref = nullptr;
        FftT* d_buf_def = nullptr;
        Complex* d_freq_ref = nullptr;
        Complex* d_freq_def = nullptr;
        T* d_chunk_pu = nullptr;
        T* d_chunk_pv = nullptr;
        uint8_t* d_chunk_valid = nullptr;
        const bool scratch_owned = (plan_cache == nullptr);

        if (!scratch_owned) {
            if (plan_cache->ensureScratch(
                    batch_cap * win_px * sizeof(FftT),
                    batch_cap * freq_px * sizeof(Complex),
                    batch_cap * sizeof(T),
                    batch_cap * sizeof(uint8_t)
                ) != FELIX_HIP_OK) {
                status = FELIX_HIP_ERR_RUNTIME;
            } else {
                d_buf_ref = static_cast<FftT*>(plan_cache->d_buf_ref);
                d_buf_def = static_cast<FftT*>(plan_cache->d_buf_def);
                d_freq_ref = static_cast<Complex*>(plan_cache->d_freq_ref);
                d_freq_def = static_cast<Complex*>(plan_cache->d_freq_def);
                d_chunk_pu = static_cast<T*>(plan_cache->d_chunk_pu);
                d_chunk_pv = static_cast<T*>(plan_cache->d_chunk_pv);
                d_chunk_valid = plan_cache->d_chunk_valid;
            }
        } else if (hipMalloc(&d_buf_ref, batch_cap * win_px * sizeof(FftT)) != hipSuccess ||
            hipMalloc(&d_buf_def, batch_cap * win_px * sizeof(FftT)) != hipSuccess ||
            hipMalloc(&d_freq_ref, batch_cap * freq_px * sizeof(Complex)) != hipSuccess ||
            hipMalloc(&d_freq_def, batch_cap * freq_px * sizeof(Complex)) != hipSuccess ||
            hipMalloc(&d_chunk_pu, batch_cap * sizeof(T)) != hipSuccess ||
            hipMalloc(&d_chunk_pv, batch_cap * sizeof(T)) != hipSuccess ||
            hipMalloc(&d_chunk_valid, batch_cap * sizeof(uint8_t)) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }

        hipfftHandle plan_r2c = 0;
        hipfftHandle plan_c2r = 0;
        bool has_r2c = false;
        bool has_c2r = false;
        bool plan_cached = false;
        const bool is_f64 = (sizeof(FftT) == sizeof(double));
        int dims[2] = { sa, sa };

        if (status == FELIX_HIP_OK && plan_cache != nullptr &&
            plan_cache->find(sa, batch_cap, is_f64, &plan_r2c, &plan_c2r)) {
            has_r2c = true;
            has_c2r = true;
            plan_cached = true;
        }
        if (status == FELIX_HIP_OK && !plan_cached) {
            const double t_plan0 = felixHostNowMs();
            if (hipfftPlanMany(
                    &plan_r2c,
                    2,
                    dims,
                    nullptr,
                    1,
                    static_cast<int>(win_px),
                    nullptr,
                    1,
                    static_cast<int>(freq_px),
                    Traits::kR2C,
                    static_cast<int>(batch_cap)
                ) != HIPFFT_SUCCESS) {
                status = FELIX_HIP_ERR_FFT;
            } else {
                has_r2c = true;
            }
            if (status == FELIX_HIP_OK) {
                if (hipfftPlanMany(
                        &plan_c2r,
                        2,
                        dims,
                        nullptr,
                        1,
                        static_cast<int>(freq_px),
                        nullptr,
                        1,
                        static_cast<int>(win_px),
                        Traits::kC2R,
                        static_cast<int>(batch_cap)
                    ) != HIPFFT_SUCCESS) {
                    status = FELIX_HIP_ERR_FFT;
                } else {
                    has_c2r = true;
                }
            }
            if (status == FELIX_HIP_OK && plan_cache != nullptr) {
                plan_cached = plan_cache->insert(
                    sa, batch_cap, is_f64, plan_r2c, plan_c2r
                );
            }
            if (fft_plan_ms_out != nullptr) {
                *fft_plan_ms_out += (felixHostNowMs() - t_plan0);
            }
        }
        double t_fft_exec0 = 0.0;
        if (fft_exec_ms_out != nullptr && status == FELIX_HIP_OK) {
            (void)hipDeviceSynchronize();
            t_fft_exec0 = felixHostNowMs();
        }

        const unsigned int workgroup_size = (win_px <= 256) ? 64u : 128u;
        for (size_t chunk_start = 0;
             status == FELIX_HIP_OK && chunk_start < desc.num_ss;
             chunk_start += batch_cap) {
            const size_t remaining = desc.num_ss - chunk_start;
            const size_t chunk_count = (remaining < batch_cap) ? remaining : batch_cap;

            hipLaunchKernelGGL(
                (mwExtractAndNormKernel<T, FftT>),
                dim3(static_cast<unsigned int>(chunk_count)),
                dim3(workgroup_size),
                0,
                0,
                d_coeff_ref,
                d_coeff_def,
                px_hori,
                px_vert,
                interp_routine,
                curr_dev.d_coords,
                curr_dev.d_active,
                curr_dev.d_seed_count,
                curr_dev.d_seed_idx,
                prev_dev.d_coords,
                prev_dev.d_u,
                prev_dev.d_v,
                (lvl > 0 && prev_dev.d_coords != nullptr) ? 1 : 0,
                chunk_start,
                chunk_count,
                desc.ss_size,
                sa,
                d_buf_ref,
                d_buf_def,
                d_chunk_pu,
                d_chunk_pv,
                d_chunk_valid
            );
            if (hipGetLastError() != hipSuccess) {
                status = FELIX_HIP_ERR_RUNTIME;
                break;
            }

            if (Traits::execR2C(plan_r2c, d_buf_ref, d_freq_ref) != HIPFFT_SUCCESS ||
                Traits::execR2C(plan_r2c, d_buf_def, d_freq_def) != HIPFFT_SUCCESS) {
                status = FELIX_HIP_ERR_FFT;
                break;
            }

            const size_t total_c = chunk_count * freq_px;
            const unsigned int c_threads = 256;
            const unsigned int c_grid =
                static_cast<unsigned int>((total_c + c_threads - 1) / c_threads);
            hipLaunchKernelGGL(
                mwConjMulKernel<Complex>,
                dim3(c_grid),
                dim3(c_threads),
                0,
                0,
                d_freq_ref,
                d_freq_def,
                total_c
            );
            if (hipGetLastError() != hipSuccess) {
                status = FELIX_HIP_ERR_RUNTIME;
                break;
            }

            if (Traits::execC2R(plan_c2r, d_freq_def, d_buf_def) != HIPFFT_SUCCESS) {
                status = FELIX_HIP_ERR_FFT;
                break;
            }

            hipLaunchKernelGGL(
                (mwPeakSubpxKernel<T, FftT>),
                dim3(static_cast<unsigned int>(chunk_count)),
                dim3(workgroup_size),
                0,
                0,
                d_buf_def,
                d_chunk_pu,
                d_chunk_pv,
                d_chunk_valid,
                chunk_start,
                chunk_count,
                sa,
                curr_dev.d_u,
                curr_dev.d_v,
                curr_dev.d_peak
            );
            if (hipGetLastError() != hipSuccess) {
                status = FELIX_HIP_ERR_RUNTIME;
                break;
            }
        }
        if (fft_exec_ms_out != nullptr && status == FELIX_HIP_OK) {
            (void)hipDeviceSynchronize();
            *fft_exec_ms_out += (felixHostNowMs() - t_fft_exec0);
        }

        if (!plan_cached) {
            const double t_dest0 = felixHostNowMs();
            if (has_c2r) (void)hipfftDestroy(plan_c2r);
            if (has_r2c) (void)hipfftDestroy(plan_r2c);
            if (fft_plan_ms_out != nullptr) {
                *fft_plan_ms_out += (felixHostNowMs() - t_dest0);
            }
        }
        if (scratch_owned) {
            if (d_chunk_valid) (void)hipFree(d_chunk_valid);
            if (d_chunk_pv) (void)hipFree(d_chunk_pv);
            if (d_chunk_pu) (void)hipFree(d_chunk_pu);
            if (d_freq_def) (void)hipFree(d_freq_def);
            if (d_freq_ref) (void)hipFree(d_freq_ref);
            if (d_buf_def) (void)hipFree(d_buf_def);
            if (d_buf_ref) (void)hipFree(d_buf_ref);
        }

        if (status != FELIX_HIP_OK) {
            break;
        }

        if (need_filter && curr_dev.d_mask != nullptr) {
            // Coarse levels are small (e.g. ~5k subsets); copy peak amps to find max_corr.
            T* host_peak = static_cast<T*>(std::malloc(desc.num_ss * sizeof(T)));
            if (host_peak == nullptr) {
                status = FELIX_HIP_ERR_RUNTIME;
                break;
            }
            if (hipMemcpy(
                    host_peak,
                    curr_dev.d_peak,
                    desc.num_ss * sizeof(T),
                    hipMemcpyDeviceToHost
                ) != hipSuccess) {
                std::free(host_peak);
                status = FELIX_HIP_ERR_RUNTIME;
                break;
            }
            T max_corr = static_cast<T>(-1e30);
            for (size_t ii = 0; ii < desc.num_ss; ++ii) {
                if (host_peak[ii] > max_corr) {
                    max_corr = host_peak[ii];
                }
            }
            std::free(host_peak);
            const T eps = static_cast<T>(1e-6);
            if (max_corr > eps) {
                const T log_max_corr = std::log1p(max_corr);
                T* d_u_new = nullptr;
                T* d_v_new = nullptr;
                if (hipMalloc(&d_u_new, desc.num_ss * sizeof(T)) != hipSuccess ||
                    hipMalloc(&d_v_new, desc.num_ss * sizeof(T)) != hipSuccess) {
                    if (d_u_new) (void)hipFree(d_u_new);
                    if (d_v_new) (void)hipFree(d_v_new);
                    status = FELIX_HIP_ERR_RUNTIME;
                    break;
                }
                const unsigned int f_threads = 256;
                const unsigned int f_grid =
                    static_cast<unsigned int>((desc.num_ss + f_threads - 1) / f_threads);
                hipLaunchKernelGGL(
                    mwOutlierFilterKernel<T>,
                    dim3(f_grid),
                    dim3(f_threads),
                    0,
                    0,
                    curr_dev.d_coords,
                    curr_dev.d_mask,
                    desc.grid_nx,
                    desc.grid_ny,
                    desc.step,
                    desc.num_ss,
                    curr_dev.d_u,
                    curr_dev.d_v,
                    curr_dev.d_peak,
                    log_max_corr,
                    fft_filter_threshold,
                    fft_filter_radius,
                    fft_filter_corr_power,
                    eps,
                    d_u_new,
                    d_v_new
                );
                if (hipGetLastError() != hipSuccess) {
                    (void)hipFree(d_u_new);
                    (void)hipFree(d_v_new);
                    status = FELIX_HIP_ERR_RUNTIME;
                    break;
                }
                (void)hipFree(curr_dev.d_u);
                (void)hipFree(curr_dev.d_v);
                curr_dev.d_u = d_u_new;
                curr_dev.d_v = d_v_new;
            }
        }

        prev_dev.freeAll();
        prev_dev = curr_dev;
        curr_dev = DeviceLevelData<T>{};
    }

    curr_dev.freeAll();
    if (status != FELIX_HIP_OK) {
        prev_dev.freeAll();
        return status;
    }

    // Transfer ownership of finest level arrays to caller.
    *d_finest_u_out = prev_dev.d_u;
    *d_finest_v_out = prev_dev.d_v;
    *d_finest_coords_out = prev_dev.d_coords;
    *d_finest_active_out = prev_dev.d_active;
    prev_dev.d_u = nullptr;
    prev_dev.d_v = nullptr;
    prev_dev.d_coords = nullptr;
    prev_dev.d_active = nullptr;
    prev_dev.freeAll();
    return FELIX_HIP_OK;
}

template <typename T>
int runMultiwindowOnDevice(
    const T* d_coeff_ref,
    const T* d_coeff_def,
    int px_hori,
    int px_vert,
    int interp_routine,
    const MwLevelHostDesc<T>* levels,
    size_t num_levels,
    bool fft_filter,
    T fft_filter_threshold,
    int fft_filter_radius,
    T fft_filter_corr_power,
    T** d_finest_u_out,
    T** d_finest_v_out,
    T** d_finest_coords_out,
    uint8_t** d_finest_active_out,
    double* fft_plan_ms_out = nullptr,
    double* fft_exec_ms_out = nullptr,
    FftPlanCache* plan_cache = nullptr,
    bool fft_use_f32 = true
) {
    if (fft_use_f32) {
        return runMultiwindowOnDeviceImpl<T, float>(
            d_coeff_ref,
            d_coeff_def,
            px_hori,
            px_vert,
            interp_routine,
            levels,
            num_levels,
            fft_filter,
            fft_filter_threshold,
            fft_filter_radius,
            fft_filter_corr_power,
            d_finest_u_out,
            d_finest_v_out,
            d_finest_coords_out,
            d_finest_active_out,
            fft_plan_ms_out,
            fft_exec_ms_out,
            plan_cache
        );
    }
    return runMultiwindowOnDeviceImpl<T, T>(
        d_coeff_ref,
        d_coeff_def,
        px_hori,
        px_vert,
        interp_routine,
        levels,
        num_levels,
        fft_filter,
        fft_filter_threshold,
        fft_filter_radius,
        fft_filter_corr_power,
        d_finest_u_out,
        d_finest_v_out,
        d_finest_coords_out,
        d_finest_active_out,
        fft_plan_ms_out,
        fft_exec_ms_out,
        plan_cache
    );
}

}  // namespace felix_hip

#endif  // FELIX_HIP_MULTIWINDOW_HPP
