#ifndef FELIX_HIP_BSPLINE_HPP
#define FELIX_HIP_BSPLINE_HPP

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace felix_hip {

template <typename T>
__device__ __forceinline__ T bsplineSqrt3() {
    return static_cast<T>(1.732050807568877293527446341505872367);
}

template <typename T>
__global__ void copyPadImageKernel(
    const T* __restrict__ src_img,
    T* __restrict__ coeff_padded,
    int px_hori,
    int px_vert
) {
    const int padded_hori = px_hori + 4;
    const int padded_vert = px_vert + 4;
    const int xx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int yy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (xx >= padded_hori || yy >= padded_vert) {
        return;
    }
    int src_x = xx - 2;
    if (src_x < 0) {
        src_x = 0;
    } else if (src_x >= px_hori) {
        src_x = px_hori - 1;
    }
    int src_y = yy - 2;
    if (src_y < 0) {
        src_y = 0;
    } else if (src_y >= px_vert) {
        src_y = px_vert - 1;
    }
    coeff_padded[static_cast<size_t>(yy) * padded_hori + xx] =
        src_img[static_cast<size_t>(src_y) * px_hori + src_x];
}

template <typename T>
__global__ void bsplinePrefilterXKernel(
    T* __restrict__ coeff_padded,
    int padded_hori,
    int padded_vert
) {
    const int yy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (yy >= padded_vert) {
        return;
    }
    const T pole = bsplineSqrt3<T>() - static_cast<T>(2.0);
    const T lambda = (static_cast<T>(1.0) - pole) *
                     (static_cast<T>(1.0) - static_cast<T>(1.0) / pole);
    const T end_scale = pole / (pole * pole - static_cast<T>(1.0));

    T* row = coeff_padded + static_cast<size_t>(yy) * padded_hori;
    for (int xx = 0; xx < padded_hori; ++xx) {
        row[xx] *= lambda;
    }
    for (int xx = 1; xx < padded_hori; ++xx) {
        row[xx] += pole * row[xx - 1];
    }
    row[padded_hori - 1] *= end_scale;
    for (int xx = padded_hori - 2; xx >= 0; --xx) {
        row[xx] = pole * (row[xx + 1] - row[xx]);
    }
}

template <typename T>
__global__ void bsplinePrefilterYKernel(
    T* __restrict__ coeff_padded,
    int padded_hori,
    int padded_vert
) {
    const int xx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (xx >= padded_hori) {
        return;
    }
    const T pole = bsplineSqrt3<T>() - static_cast<T>(2.0);
    const T lambda = (static_cast<T>(1.0) - pole) *
                     (static_cast<T>(1.0) - static_cast<T>(1.0) / pole);
    const T end_scale = pole / (pole * pole - static_cast<T>(1.0));
    const size_t stride = static_cast<size_t>(padded_hori);

    for (int yy = 0; yy < padded_vert; ++yy) {
        coeff_padded[static_cast<size_t>(yy) * stride + xx] *= lambda;
    }
    for (int yy = 1; yy < padded_vert; ++yy) {
        coeff_padded[static_cast<size_t>(yy) * stride + xx] +=
            pole * coeff_padded[static_cast<size_t>(yy - 1) * stride + xx];
    }
    coeff_padded[static_cast<size_t>(padded_vert - 1) * stride + xx] *= end_scale;
    for (int yy = padded_vert - 2; yy >= 0; --yy) {
        const T next_val = coeff_padded[static_cast<size_t>(yy + 1) * stride + xx];
        const T cur_val = coeff_padded[static_cast<size_t>(yy) * stride + xx];
        coeff_padded[static_cast<size_t>(yy) * stride + xx] = pole * (next_val - cur_val);
    }
}

template <typename T>
hipError_t launchBsplinePrefilter(
    const T* d_src_img,
    T* d_coeff_padded,
    int px_hori,
    int px_vert,
    hipStream_t stream = 0
) {
    const int padded_hori = px_hori + 4;
    const int padded_vert = px_vert + 4;

    dim3 copy_block(16, 16);
    dim3 copy_grid(
        static_cast<unsigned int>((padded_hori + 15) / 16),
        static_cast<unsigned int>((padded_vert + 15) / 16)
    );
    hipLaunchKernelGGL(
        copyPadImageKernel<T>,
        copy_grid,
        copy_block,
        0,
        stream,
        d_src_img,
        d_coeff_padded,
        px_hori,
        px_vert
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return err;
    }

    const unsigned int threads_1d = 256;
    const unsigned int grid_x =
        static_cast<unsigned int>((padded_vert + static_cast<int>(threads_1d) - 1) / threads_1d);
    hipLaunchKernelGGL(
        bsplinePrefilterXKernel<T>,
        dim3(grid_x),
        dim3(threads_1d),
        0,
        stream,
        d_coeff_padded,
        padded_hori,
        padded_vert
    );
    err = hipGetLastError();
    if (err != hipSuccess) {
        return err;
    }

    const unsigned int grid_y =
        static_cast<unsigned int>((padded_hori + static_cast<int>(threads_1d) - 1) / threads_1d);
    hipLaunchKernelGGL(
        bsplinePrefilterYKernel<T>,
        dim3(grid_y),
        dim3(threads_1d),
        0,
        stream,
        d_coeff_padded,
        padded_hori,
        padded_vert
    );
    return hipGetLastError();
}

template <typename T>
__device__ __forceinline__ void bsplineBasis(T t_val, T out[4]) {
    const T tt = t_val * t_val;
    const T ttt = tt * t_val;
    const T inv6 = static_cast<T>(1.0) / static_cast<T>(6.0);
    out[0] = (static_cast<T>(1.0) - static_cast<T>(3.0) * t_val +
              static_cast<T>(3.0) * tt - ttt) * inv6;
    out[1] = (static_cast<T>(4.0) - static_cast<T>(6.0) * tt +
              static_cast<T>(3.0) * ttt) * inv6;
    out[2] = (static_cast<T>(1.0) + static_cast<T>(3.0) * t_val +
              static_cast<T>(3.0) * tt - static_cast<T>(3.0) * ttt) * inv6;
    out[3] = ttt * inv6;
}

template <typename T>
__device__ __forceinline__ void bsplineBasisDeriv(T t_val, T out[4]) {
    const T tt = t_val * t_val;
    const T inv6 = static_cast<T>(1.0) / static_cast<T>(6.0);
    out[0] = (static_cast<T>(-3.0) + static_cast<T>(6.0) * t_val -
              static_cast<T>(3.0) * tt) * inv6;
    out[1] = (static_cast<T>(-12.0) * t_val + static_cast<T>(9.0) * tt) * inv6;
    out[2] = (static_cast<T>(3.0) + static_cast<T>(6.0) * t_val -
              static_cast<T>(9.0) * tt) * inv6;
    out[3] = (static_cast<T>(3.0) * tt) * inv6;
}

template <typename T>
__device__ __forceinline__ T evalBspline(
    const T* __restrict__ coeff_padded,
    int px_hori,
    int px_vert,
    T subpx_x,
    T subpx_y
) {
    const T max_x = static_cast<T>(px_hori - 1);
    const T max_y = static_cast<T>(px_vert - 1);
    T cx = subpx_x;
    if (!(cx >= static_cast<T>(0.0))) {
        cx = static_cast<T>(0.0);
    } else if (cx > max_x) {
        cx = max_x;
    }
    T cy = subpx_y;
    if (!(cy >= static_cast<T>(0.0))) {
        cy = static_cast<T>(0.0);
    } else if (cy > max_y) {
        cy = max_y;
    }

    const int ix_base = static_cast<int>(cx);
    const int iy_base = static_cast<int>(cy);
    const int ix = ix_base + 2;
    const int iy = iy_base + 2;
    const T tx = cx - static_cast<T>(ix_base);
    const T ty = cy - static_cast<T>(iy_base);

    T bx[4];
    T by[4];
    bsplineBasis<T>(tx, bx);
    bsplineBasis<T>(ty, by);

    const size_t stride = static_cast<size_t>(px_hori + 4);
    const T* r0 = coeff_padded + static_cast<size_t>(iy - 1) * stride;
    const T* r1 = coeff_padded + static_cast<size_t>(iy) * stride;
    const T* r2 = coeff_padded + static_cast<size_t>(iy + 1) * stride;
    const T* r3 = coeff_padded + static_cast<size_t>(iy + 2) * stride;

    const int x0 = ix - 1;
    const int x1 = ix;
    const int x2 = ix + 1;
    const int x3 = ix + 2;

    const T sum0 = r0[x0] * bx[0] + r0[x1] * bx[1] + r0[x2] * bx[2] + r0[x3] * bx[3];
    const T sum1 = r1[x0] * bx[0] + r1[x1] * bx[1] + r1[x2] * bx[2] + r1[x3] * bx[3];
    const T sum2 = r2[x0] * bx[0] + r2[x1] * bx[1] + r2[x2] * bx[2] + r2[x3] * bx[3];
    const T sum3 = r3[x0] * bx[0] + r3[x1] * bx[1] + r3[x2] * bx[2] + r3[x3] * bx[3];

    return sum0 * by[0] + sum1 * by[1] + sum2 * by[2] + sum3 * by[3];
}

template <typename T>
__device__ __forceinline__ void evalBsplineAndDerivs(
    const T* __restrict__ coeff_padded,
    int px_hori,
    int px_vert,
    T subpx_x,
    T subpx_y,
    T* val_out,
    T* dx_out,
    T* dy_out
) {
    const T max_x = static_cast<T>(px_hori - 1);
    const T max_y = static_cast<T>(px_vert - 1);
    T cx = subpx_x;
    if (!(cx >= static_cast<T>(0.0))) {
        cx = static_cast<T>(0.0);
    } else if (cx > max_x) {
        cx = max_x;
    }
    T cy = subpx_y;
    if (!(cy >= static_cast<T>(0.0))) {
        cy = static_cast<T>(0.0);
    } else if (cy > max_y) {
        cy = max_y;
    }

    const int ix_base = static_cast<int>(cx);
    const int iy_base = static_cast<int>(cy);
    const int ix = ix_base + 2;
    const int iy = iy_base + 2;
    const T tx = cx - static_cast<T>(ix_base);
    const T ty = cy - static_cast<T>(iy_base);

    T bx[4];
    T by[4];
    T dbx[4];
    T dby[4];
    bsplineBasis<T>(tx, bx);
    bsplineBasis<T>(ty, by);
    bsplineBasisDeriv<T>(tx, dbx);
    bsplineBasisDeriv<T>(ty, dby);

    const size_t stride = static_cast<size_t>(px_hori + 4);
    const T* r0 = coeff_padded + static_cast<size_t>(iy - 1) * stride;
    const T* r1 = coeff_padded + static_cast<size_t>(iy) * stride;
    const T* r2 = coeff_padded + static_cast<size_t>(iy + 1) * stride;
    const T* r3 = coeff_padded + static_cast<size_t>(iy + 2) * stride;

    const int x0 = ix - 1;
    const int x1 = ix;
    const int x2 = ix + 1;
    const int x3 = ix + 2;

    const T sf0 = r0[x0] * bx[0] + r0[x1] * bx[1] + r0[x2] * bx[2] + r0[x3] * bx[3];
    const T sf1 = r1[x0] * bx[0] + r1[x1] * bx[1] + r1[x2] * bx[2] + r1[x3] * bx[3];
    const T sf2 = r2[x0] * bx[0] + r2[x1] * bx[1] + r2[x2] * bx[2] + r2[x3] * bx[3];
    const T sf3 = r3[x0] * bx[0] + r3[x1] * bx[1] + r3[x2] * bx[2] + r3[x3] * bx[3];

    const T sdx0 = r0[x0] * dbx[0] + r0[x1] * dbx[1] + r0[x2] * dbx[2] + r0[x3] * dbx[3];
    const T sdx1 = r1[x0] * dbx[0] + r1[x1] * dbx[1] + r1[x2] * dbx[2] + r1[x3] * dbx[3];
    const T sdx2 = r2[x0] * dbx[0] + r2[x1] * dbx[1] + r2[x2] * dbx[2] + r2[x3] * dbx[3];
    const T sdx3 = r3[x0] * dbx[0] + r3[x1] * dbx[1] + r3[x2] * dbx[2] + r3[x3] * dbx[3];

    *val_out = sf0 * by[0] + sf1 * by[1] + sf2 * by[2] + sf3 * by[3];
    *dx_out = sdx0 * by[0] + sdx1 * by[1] + sdx2 * by[2] + sdx3 * by[3];
    *dy_out = sf0 * dby[0] + sf1 * dby[1] + sf2 * dby[2] + sf3 * dby[3];
}

}  // namespace felix_hip

#endif  // FELIX_HIP_BSPLINE_HPP
