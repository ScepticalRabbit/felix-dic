#ifndef FELIX_GAUSSIAN_HIP_HPP
#define FELIX_GAUSSIAN_HIP_HPP

#include <hip/hip_runtime.h>

#include <cmath>

namespace felix_hip {

static constexpr int MAX_GAUSSIAN_RADIUS = 32;
static constexpr int MAX_GAUSSIAN_KSIZE = 2 * MAX_GAUSSIAN_RADIUS + 1;

template <typename T>
struct GaussianKernel1D {
    T w[MAX_GAUSSIAN_KSIZE];
};

template <typename T>
__global__ void gaussianHorizKernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int width,
    int height,
    int radius,
    GaussianKernel1D<T> kern
) {
    const int xx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int yy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (xx >= width || yy >= height) return;

    const int row_off = yy * width;
    T accum = static_cast<T>(0);
    for (int tap = -radius; tap <= radius; ++tap) {
        int cx = xx + tap;
        if (cx < 0) cx = 0;
        else if (cx >= width) cx = width - 1;
        accum += src[row_off + cx] * kern.w[tap + radius];
    }
    dst[row_off + xx] = accum;
}

template <typename T>
__global__ void gaussianVertKernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int width,
    int height,
    int radius,
    GaussianKernel1D<T> kern
) {
    const int xx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int yy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (xx >= width || yy >= height) return;

    T accum = static_cast<T>(0);
    for (int tap = -radius; tap <= radius; ++tap) {
        int cy = yy + tap;
        if (cy < 0) cy = 0;
        else if (cy >= height) cy = height - 1;
        accum += src[cy * width + xx] * kern.w[tap + radius];
    }
    dst[yy * width + xx] = accum;
}

template <typename T>
inline hipError_t launchGaussianFilter(
    T* d_img,
    T* d_tmp,
    int width,
    int height,
    int kernel_size,
    double sigma
) {
    if (kernel_size <= 1) return hipSuccess;
    if ((kernel_size % 2) == 0 || sigma <= 0.0) return hipErrorInvalidValue;
    const int radius = kernel_size / 2;
    if (radius > MAX_GAUSSIAN_RADIUS) return hipErrorInvalidValue;

    GaussianKernel1D<T> kern{};
    const T denom = static_cast<T>(2.0 * sigma * sigma);
    T sum = static_cast<T>(0);
    for (int kk = -radius; kk <= radius; ++kk) {
        const T k_sq = static_cast<T>(kk * kk);
        const T weight = std::exp(-k_sq / denom);
        kern.w[kk + radius] = weight;
        sum += weight;
    }
    for (int ii = 0; ii < kernel_size; ++ii) {
        kern.w[ii] /= sum;
    }

    const dim3 block(16, 16);
    const dim3 grid(
        static_cast<unsigned int>((width + 15) / 16),
        static_cast<unsigned int>((height + 15) / 16)
    );

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(gaussianHorizKernel<T>),
        grid,
        block,
        0,
        0,
        d_img,
        d_tmp,
        width,
        height,
        radius,
        kern
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(gaussianVertKernel<T>),
        grid,
        block,
        0,
        0,
        d_tmp,
        d_img,
        width,
        height,
        radius,
        kern
    );
    return hipGetLastError();
}

} // namespace felix_hip

#endif /* FELIX_GAUSSIAN_HIP_HPP */
