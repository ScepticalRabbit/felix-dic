#ifndef FELIX_HIP_HERMITE_HPP
#define FELIX_HIP_HERMITE_HPP

#include "bspline_hip.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace felix_hip {

static constexpr int FELIX_INTERP_BSPLINE = 0;
static constexpr int FELIX_INTERP_HERMITE = 1;

template <typename T>
__device__ __forceinline__ T hermiteGammaLimit() {
    // 2 - sqrt(3), exact limit of gamma[i] = 1 / (4 - gamma[i-1]) for i >= 24.
    return static_cast<T>(2.0) - bsplineSqrt3<T>();
}

template <typename T>
__global__ void hermiteDerivXKernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int px_hori,
    int px_vert
) {
    __shared__ T s_gamma[24];
    if (threadIdx.x == 0) {
        T a = static_cast<T>(4.0);
        T g = static_cast<T>(0.25);
        s_gamma[0] = g;
        for (int kk = 1; kk < 24; ++kk) {
            a = static_cast<T>(4.0) - g;
            g = static_cast<T>(1.0) / a;
            s_gamma[kk] = g;
        }
    }
    __syncthreads();

    const int yy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (yy >= px_vert) return;

    const T* srow = src + static_cast<size_t>(yy) * px_hori;
    T* drow = dst + static_cast<size_t>(yy) * px_hori;

    if (px_hori < 3) {
        for (int xx = 0; xx < px_hori; ++xx) {
            drow[xx] = (xx + 1 < px_hori) ? (srow[xx + 1] - srow[xx]) : static_cast<T>(0);
        }
        return;
    }

    const int sys_size = px_hori - 2;
    T alpha = static_cast<T>(4.0);
    T gamma = static_cast<T>(0.25);

    drow[0] = static_cast<T>(0);
    drow[px_hori - 1] = static_cast<T>(0);

    T z_prev = static_cast<T>(0);
    for (int ii = 0; ii < sys_size; ++ii) {
        const T ydiff_i = srow[ii + 1] - srow[ii];
        const T ydiff_ip1 = srow[ii + 2] - srow[ii + 1];
        const T rhs = static_cast<T>(3.0) * (ydiff_ip1 - ydiff_i);

        T gamma_prev = static_cast<T>(0);
        if (ii == 0) {
            alpha = static_cast<T>(4.0);
            gamma = static_cast<T>(0.25);
        } else {
            gamma_prev = gamma;
            alpha = static_cast<T>(4.0) - gamma_prev;
            gamma = static_cast<T>(1.0) / alpha;
        }

        const T z_val = (ii == 0) ? rhs : (rhs - gamma_prev * z_prev);
        drow[ii + 1] = z_val / alpha;
        z_prev = z_val;
    }

    const T g_lim = hermiteGammaLimit<T>();
    for (int ii = sys_size - 2; ii >= 0; --ii) {
        const T g_val = (ii < 24) ? s_gamma[ii] : g_lim;
        drow[ii + 1] = drow[ii + 1] - g_val * drow[ii + 2];
    }

    const T inv3 = static_cast<T>(1.0) / static_cast<T>(3.0);
    for (int xx = 0; xx < px_hori - 1; ++xx) {
        const T dy_val = srow[xx + 1] - srow[xx];
        const T s_i = drow[xx];
        const T s_ip1 = drow[xx + 1];
        drow[xx] = dy_val - (s_ip1 + static_cast<T>(2.0) * s_i) * inv3;
    }
    drow[px_hori - 1] = static_cast<T>(0);
}

template <typename T>
__global__ void hermiteDerivYKernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int px_hori,
    int px_vert
) {
    __shared__ T s_gamma[24];
    if (threadIdx.x == 0) {
        T a = static_cast<T>(4.0);
        T g = static_cast<T>(0.25);
        s_gamma[0] = g;
        for (int kk = 1; kk < 24; ++kk) {
            a = static_cast<T>(4.0) - g;
            g = static_cast<T>(1.0) / a;
            s_gamma[kk] = g;
        }
    }
    __syncthreads();

    const int xx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (xx >= px_hori) return;

    const size_t stride = static_cast<size_t>(px_hori);

    if (px_vert < 3) {
        for (int yy = 0; yy < px_vert; ++yy) {
            dst[static_cast<size_t>(yy) * stride + xx] = (yy + 1 < px_vert)
                ? (src[static_cast<size_t>(yy + 1) * stride + xx] -
                   src[static_cast<size_t>(yy) * stride + xx])
                : static_cast<T>(0);
        }
        return;
    }

    const int sys_size = px_vert - 2;
    T alpha = static_cast<T>(4.0);
    T gamma = static_cast<T>(0.25);

    dst[xx] = static_cast<T>(0);
    dst[static_cast<size_t>(px_vert - 1) * stride + xx] = static_cast<T>(0);

    T z_prev = static_cast<T>(0);
    for (int ii = 0; ii < sys_size; ++ii) {
        const T v0 = src[static_cast<size_t>(ii) * stride + xx];
        const T v1 = src[static_cast<size_t>(ii + 1) * stride + xx];
        const T v2 = src[static_cast<size_t>(ii + 2) * stride + xx];
        const T rhs = static_cast<T>(3.0) * ((v2 - v1) - (v1 - v0));

        T gamma_prev = static_cast<T>(0);
        if (ii == 0) {
            alpha = static_cast<T>(4.0);
            gamma = static_cast<T>(0.25);
        } else {
            gamma_prev = gamma;
            alpha = static_cast<T>(4.0) - gamma_prev;
            gamma = static_cast<T>(1.0) / alpha;
        }

        const T z_val = (ii == 0) ? rhs : (rhs - gamma_prev * z_prev);
        dst[static_cast<size_t>(ii + 1) * stride + xx] = z_val / alpha;
        z_prev = z_val;
    }

    const T g_lim = hermiteGammaLimit<T>();
    for (int ii = sys_size - 2; ii >= 0; --ii) {
        const T g_val = (ii < 24) ? s_gamma[ii] : g_lim;
        const size_t idx_cur = static_cast<size_t>(ii + 1) * stride + xx;
        const size_t idx_nxt = static_cast<size_t>(ii + 2) * stride + xx;
        dst[idx_cur] = dst[idx_cur] - g_val * dst[idx_nxt];
    }

    const T inv3 = static_cast<T>(1.0) / static_cast<T>(3.0);
    for (int yy = 0; yy < px_vert - 1; ++yy) {
        const size_t idx0 = static_cast<size_t>(yy) * stride + xx;
        const size_t idx1 = static_cast<size_t>(yy + 1) * stride + xx;
        const T dy_val = src[idx1] - src[idx0];
        const T s_i = dst[idx0];
        const T s_ip1 = dst[idx1];
        dst[idx0] = dy_val - (s_ip1 + static_cast<T>(2.0) * s_i) * inv3;
    }
    dst[static_cast<size_t>(px_vert - 1) * stride + xx] = static_cast<T>(0);
}

template <typename T>
inline hipError_t launchHermitePrefilter(
    const T* d_src_img,
    T* d_hermite_buf,
    int px_hori,
    int px_vert,
    hipStream_t stream = 0
) {
    const size_t num_px = static_cast<size_t>(px_hori) * static_cast<size_t>(px_vert);
    T* d_plane_img = d_hermite_buf;
    T* d_plane_dx = d_hermite_buf + num_px;
    T* d_plane_dy = d_hermite_buf + 2 * num_px;
    T* d_plane_dxy = d_hermite_buf + 3 * num_px;

    hipError_t err = hipMemcpyAsync(
        d_plane_img,
        d_src_img,
        num_px * sizeof(T),
        hipMemcpyDeviceToDevice,
        stream
    );
    if (err != hipSuccess) return err;

    const unsigned int threads_1d = 256;
    const unsigned int grid_rows =
        static_cast<unsigned int>((px_vert + static_cast<int>(threads_1d) - 1) / threads_1d);
    const unsigned int grid_cols =
        static_cast<unsigned int>((px_hori + static_cast<int>(threads_1d) - 1) / threads_1d);

    hipLaunchKernelGGL(
        hermiteDerivXKernel<T>,
        dim3(grid_rows),
        dim3(threads_1d),
        0,
        stream,
        d_plane_img,
        d_plane_dx,
        px_hori,
        px_vert
    );
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(
        hermiteDerivYKernel<T>,
        dim3(grid_cols),
        dim3(threads_1d),
        0,
        stream,
        d_plane_img,
        d_plane_dy,
        px_hori,
        px_vert
    );
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(
        hermiteDerivXKernel<T>,
        dim3(grid_rows),
        dim3(threads_1d),
        0,
        stream,
        d_plane_dy,
        d_plane_dxy,
        px_hori,
        px_vert
    );
    return hipGetLastError();
}

template <typename T>
__device__ __forceinline__ void evalHermiteAndDerivs(
    const T* __restrict__ hermite_buf,
    int px_hori,
    int px_vert,
    T subpx_x,
    T subpx_y,
    T* f_out,
    T* dfdx_out,
    T* dfdy_out
) {
    const int max_xi = px_hori - 2;
    const int max_yi = px_vert - 2;
    int xi = 0;
    if (!(subpx_x >= static_cast<T>(0.0))) {
        xi = 0;
    } else if (subpx_x > static_cast<T>(max_xi)) {
        xi = max_xi;
    } else {
        xi = static_cast<int>(subpx_x);
    }
    int yi = 0;
    if (!(subpx_y >= static_cast<T>(0.0))) {
        yi = 0;
    } else if (subpx_y > static_cast<T>(max_yi)) {
        yi = max_yi;
    } else {
        yi = static_cast<int>(subpx_y);
    }

    const size_t stride = static_cast<size_t>(px_hori);
    const size_t num_px = stride * static_cast<size_t>(px_vert);
    const T* plane_img = hermite_buf;
    const T* plane_dx = hermite_buf + num_px;
    const T* plane_dy = hermite_buf + 2 * num_px;
    const T* plane_dxy = hermite_buf + 3 * num_px;

    const size_t idx00 = static_cast<size_t>(yi) * stride + static_cast<size_t>(xi);
    const size_t idx01 = static_cast<size_t>(yi + 1) * stride + static_cast<size_t>(xi);
    const size_t idx10 = idx00 + 1;
    const size_t idx11 = idx01 + 1;

    const T d00 = plane_img[idx00];
    const T d01 = plane_img[idx01];
    const T d10 = plane_img[idx10];
    const T d11 = plane_img[idx11];

    const T dx00 = plane_dx[idx00];
    const T dx01 = plane_dx[idx01];
    const T dx10 = plane_dx[idx10];
    const T dx11 = plane_dx[idx11];

    const T dy00 = plane_dy[idx00];
    const T dy01 = plane_dy[idx01];
    const T dy10 = plane_dy[idx10];
    const T dy11 = plane_dy[idx11];

    const T dxy00 = plane_dxy[idx00];
    const T dxy01 = plane_dxy[idx01];
    const T dxy10 = plane_dxy[idx10];
    const T dxy11 = plane_dxy[idx11];

    const T t_1 = subpx_x - static_cast<T>(xi);
    const T u_1 = subpx_y - static_cast<T>(yi);
    const T t_2 = t_1 * t_1;
    const T u_2 = u_1 * u_1;
    const T t_3 = t_1 * t_2;
    const T u_3 = u_1 * u_2;

    const T c00 = d00;
    const T c01 = dy00;
    const T c02 = static_cast<T>(-3.0) * d00 + static_cast<T>(3.0) * d01 -
                  static_cast<T>(2.0) * dy00 - dy01;
    const T c03 = static_cast<T>(2.0) * d00 - static_cast<T>(2.0) * d01 + dy00 + dy01;

    const T c10 = dx00;
    const T c11 = dxy00;
    const T c12 = static_cast<T>(-3.0) * dx00 + static_cast<T>(3.0) * dx01 -
                  static_cast<T>(2.0) * dxy00 - dxy01;
    const T c13 = static_cast<T>(2.0) * dx00 - static_cast<T>(2.0) * dx01 + dxy00 + dxy01;

    const T c20 = static_cast<T>(-3.0) * d00 + static_cast<T>(3.0) * d10 -
                  static_cast<T>(2.0) * dx00 - dx10;
    const T c21 = static_cast<T>(-3.0) * dy00 + static_cast<T>(3.0) * dy10 -
                  static_cast<T>(2.0) * dxy00 - dxy10;
    const T c22 = static_cast<T>(9.0) * d00 - static_cast<T>(9.0) * d10 +
                  static_cast<T>(9.0) * d11 - static_cast<T>(9.0) * d01 +
                  static_cast<T>(6.0) * dx00 + static_cast<T>(3.0) * dx10 -
                  static_cast<T>(3.0) * dx11 - static_cast<T>(6.0) * dx01 +
                  static_cast<T>(6.0) * dy00 - static_cast<T>(6.0) * dy10 -
                  static_cast<T>(3.0) * dy11 + static_cast<T>(3.0) * dy01 +
                  static_cast<T>(4.0) * dxy00 + static_cast<T>(2.0) * dxy10 +
                  dxy11 + static_cast<T>(2.0) * dxy01;
    const T c23 = static_cast<T>(-6.0) * d00 + static_cast<T>(6.0) * d10 -
                  static_cast<T>(6.0) * d11 + static_cast<T>(6.0) * d01 -
                  static_cast<T>(4.0) * dx00 - static_cast<T>(2.0) * dx10 +
                  static_cast<T>(2.0) * dx11 + static_cast<T>(4.0) * dx01 -
                  static_cast<T>(3.0) * dy00 + static_cast<T>(3.0) * dy10 +
                  static_cast<T>(3.0) * dy11 - static_cast<T>(3.0) * dy01 -
                  static_cast<T>(2.0) * dxy00 - dxy10 - dxy11 -
                  static_cast<T>(2.0) * dxy01;

    const T c30 = static_cast<T>(2.0) * d00 - static_cast<T>(2.0) * d10 + dx00 + dx10;
    const T c31 = static_cast<T>(2.0) * dy00 - static_cast<T>(2.0) * dy10 + dxy00 + dxy10;
    const T c32 = static_cast<T>(-6.0) * d00 + static_cast<T>(6.0) * d10 -
                  static_cast<T>(6.0) * d11 + static_cast<T>(6.0) * d01 -
                  static_cast<T>(3.0) * dx00 - static_cast<T>(3.0) * dx10 +
                  static_cast<T>(3.0) * dx11 + static_cast<T>(3.0) * dx01 -
                  static_cast<T>(4.0) * dy00 + static_cast<T>(4.0) * dy10 +
                  static_cast<T>(2.0) * dy11 - static_cast<T>(2.0) * dy01 -
                  static_cast<T>(2.0) * dxy00 - static_cast<T>(2.0) * dxy10 -
                  dxy11 - dxy01;
    const T c33 = static_cast<T>(4.0) * d00 - static_cast<T>(4.0) * d10 +
                  static_cast<T>(4.0) * d11 - static_cast<T>(4.0) * d01 +
                  static_cast<T>(2.0) * dx00 + static_cast<T>(2.0) * dx10 -
                  static_cast<T>(2.0) * dx11 - static_cast<T>(2.0) * dx01 +
                  static_cast<T>(2.0) * dy00 - static_cast<T>(2.0) * dy10 -
                  static_cast<T>(2.0) * dy11 + static_cast<T>(2.0) * dy01 +
                  dxy00 + dxy10 + dxy11 + dxy01;

    const T row0 = c00 + c01 * u_1 + c02 * u_2 + c03 * u_3;
    const T row1 = c10 + c11 * u_1 + c12 * u_2 + c13 * u_3;
    const T row2 = c20 + c21 * u_1 + c22 * u_2 + c23 * u_3;
    const T row3 = c30 + c31 * u_1 + c32 * u_2 + c33 * u_3;

    const T drow0 = c01 + static_cast<T>(2.0) * c02 * u_1 + static_cast<T>(3.0) * c03 * u_2;
    const T drow1 = c11 + static_cast<T>(2.0) * c12 * u_1 + static_cast<T>(3.0) * c13 * u_2;
    const T drow2 = c21 + static_cast<T>(2.0) * c22 * u_1 + static_cast<T>(3.0) * c23 * u_2;
    const T drow3 = c31 + static_cast<T>(2.0) * c32 * u_1 + static_cast<T>(3.0) * c33 * u_2;

    *f_out = row0 + row1 * t_1 + row2 * t_2 + row3 * t_3;
    *dfdx_out = row1 + static_cast<T>(2.0) * row2 * t_1 + static_cast<T>(3.0) * row3 * t_2;
    *dfdy_out = drow0 + drow1 * t_1 + drow2 * t_2 + drow3 * t_3;
}

template <typename T>
__device__ __forceinline__ T evalHermite(
    const T* __restrict__ hermite_buf,
    int px_hori,
    int px_vert,
    T subpx_x,
    T subpx_y
) {
    T f_val = static_cast<T>(0);
    T dfdx = static_cast<T>(0);
    T dfdy = static_cast<T>(0);
    evalHermiteAndDerivs<T>(
        hermite_buf,
        px_hori,
        px_vert,
        subpx_x,
        subpx_y,
        &f_val,
        &dfdx,
        &dfdy
    );
    return f_val;
}

template <typename T>
__device__ __forceinline__ T evalInterp(
    int interp_routine,
    const T* __restrict__ coeff_buf,
    int px_hori,
    int px_vert,
    T subpx_x,
    T subpx_y
) {
    if (interp_routine == FELIX_INTERP_HERMITE) {
        return evalHermite<T>(coeff_buf, px_hori, px_vert, subpx_x, subpx_y);
    }
    return evalBspline<T>(coeff_buf, px_hori, px_vert, subpx_x, subpx_y);
}

template <typename T>
__device__ __forceinline__ void evalInterpAndDerivs(
    int interp_routine,
    const T* __restrict__ coeff_buf,
    int px_hori,
    int px_vert,
    T subpx_x,
    T subpx_y,
    T* f_out,
    T* dfdx_out,
    T* dfdy_out
) {
    if (interp_routine == FELIX_INTERP_HERMITE) {
        evalHermiteAndDerivs<T>(
            coeff_buf,
            px_hori,
            px_vert,
            subpx_x,
            subpx_y,
            f_out,
            dfdx_out,
            dfdy_out
        );
        return;
    }
    evalBsplineAndDerivs<T>(
        coeff_buf,
        px_hori,
        px_vert,
        subpx_x,
        subpx_y,
        f_out,
        dfdx_out,
        dfdy_out
    );
}

} // namespace felix_hip

#endif /* FELIX_HIP_HERMITE_HPP */
