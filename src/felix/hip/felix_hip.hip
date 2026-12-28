#include "felix_hip.h"
#include "bspline_hip.hpp"
#include "gaussian_hip.hpp"
#include "hermite_hip.hpp"
#include "icgn_hip.hpp"
#include "multiwindow_hip.hpp"

#include <hip/hip_runtime.h>
#include <hipfft/hipfft.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>

struct FelixHipWorkspace {
    felix_hip::FftPlanCache plan_cache;

    void* d_img = nullptr;
    void* d_img_tmp = nullptr;
    void* d_coeff_ref = nullptr;
    void* d_coeff_def = nullptr;
    void* h_pinned_img = nullptr;
    size_t img_cap_bytes = 0;
    size_t padded_cap_bytes = 0;
    size_t pinned_cap_bytes = 0;

    const void* cached_ref_ptr = nullptr;
    int cached_ref_hori = 0;
    int cached_ref_vert = 0;
    size_t cached_ref_elem_size = 0;
    int cached_ref_filter_kernel = 0;
    double cached_ref_filter_sigma = 0.0;
    int cached_ref_interp_routine = -1;

    void* d_out_u = nullptr;
    void* d_out_v = nullptr;
    void* d_out_cost = nullptr;
    void* d_out_ftol = nullptr;
    void* d_out_xtol = nullptr;
    int32_t* d_out_iter = nullptr;
    uint8_t* d_out_conv = nullptr;
    uint8_t* d_out_valid = nullptr;
    void* d_out_p = nullptr;
    uint32_t* d_failed_list = nullptr;
    uint32_t* d_failed_count = nullptr;
    size_t ss_cap_count = 0;
    size_t ss_cap_elem_size = 0;

    // Temporal seeding cache (finest-level coords/active + previous frame u/v).
    void* d_prev_u = nullptr;
    void* d_prev_v = nullptr;
    void* d_finest_coords = nullptr;
    uint8_t* d_finest_active = nullptr;
    size_t temporal_ss_count = 0;
    size_t temporal_elem_size = 0;
    bool has_temporal_seed = false;

    // Persistent repair-wave scratch buffers.
    uint8_t* d_neigh_count = nullptr;
    int32_t* d_neigh = nullptr;
    uint8_t* d_tried_mask = nullptr;
    uint32_t* d_wave_ss = nullptr;
    uint32_t* d_wave_nb = nullptr;
    uint32_t* d_wave_len = nullptr;
    uint32_t* d_recovered = nullptr;
    size_t repair_ss_cap = 0;

    void invalidateRef() {
        cached_ref_ptr = nullptr;
        has_temporal_seed = false;
    }

    int ensureRepairBuffers(size_t num_ss) {
        if (num_ss <= repair_ss_cap) {
            return FELIX_HIP_OK;
        }
        if (d_recovered) (void)hipFree(d_recovered);
        if (d_wave_len) (void)hipFree(d_wave_len);
        if (d_wave_nb) (void)hipFree(d_wave_nb);
        if (d_wave_ss) (void)hipFree(d_wave_ss);
        if (d_tried_mask) (void)hipFree(d_tried_mask);
        if (d_neigh) (void)hipFree(d_neigh);
        if (d_neigh_count) (void)hipFree(d_neigh_count);
        d_recovered = nullptr;
        d_wave_len = nullptr;
        d_wave_nb = nullptr;
        d_wave_ss = nullptr;
        d_tried_mask = nullptr;
        d_neigh = nullptr;
        d_neigh_count = nullptr;
        repair_ss_cap = 0;

        if (hipMalloc(&d_neigh_count, num_ss * sizeof(uint8_t)) != hipSuccess ||
            hipMalloc(&d_neigh, 4 * num_ss * sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&d_tried_mask, num_ss * sizeof(uint8_t)) != hipSuccess ||
            hipMalloc(&d_wave_ss, num_ss * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(&d_wave_nb, num_ss * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(&d_wave_len, sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(&d_recovered, sizeof(uint32_t)) != hipSuccess) {
            return FELIX_HIP_ERR_RUNTIME;
        }
        repair_ss_cap = num_ss;
        return FELIX_HIP_OK;
    }

    void destroy() {
        plan_cache.clear();
        if (d_recovered) (void)hipFree(d_recovered);
        if (d_wave_len) (void)hipFree(d_wave_len);
        if (d_wave_nb) (void)hipFree(d_wave_nb);
        if (d_wave_ss) (void)hipFree(d_wave_ss);
        if (d_tried_mask) (void)hipFree(d_tried_mask);
        if (d_neigh) (void)hipFree(d_neigh);
        if (d_neigh_count) (void)hipFree(d_neigh_count);
        if (d_finest_active) (void)hipFree(d_finest_active);
        if (d_finest_coords) (void)hipFree(d_finest_coords);
        if (d_prev_v) (void)hipFree(d_prev_v);
        if (d_prev_u) (void)hipFree(d_prev_u);
        if (d_failed_count) (void)hipFree(d_failed_count);
        if (d_failed_list) (void)hipFree(d_failed_list);
        if (d_out_p) (void)hipFree(d_out_p);
        if (d_out_valid) (void)hipFree(d_out_valid);
        if (d_out_conv) (void)hipFree(d_out_conv);
        if (d_out_iter) (void)hipFree(d_out_iter);
        if (d_out_xtol) (void)hipFree(d_out_xtol);
        if (d_out_ftol) (void)hipFree(d_out_ftol);
        if (d_out_cost) (void)hipFree(d_out_cost);
        if (d_out_v) (void)hipFree(d_out_v);
        if (d_out_u) (void)hipFree(d_out_u);
        if (h_pinned_img) (void)hipHostFree(h_pinned_img);
        if (d_coeff_def) (void)hipFree(d_coeff_def);
        if (d_coeff_ref) (void)hipFree(d_coeff_ref);
        if (d_img_tmp) (void)hipFree(d_img_tmp);
        if (d_img) (void)hipFree(d_img);
    }

    int ensureImageBuffers(size_t img_bytes, size_t padded_bytes) {
        if (img_bytes > img_cap_bytes) {
            if (d_img_tmp) (void)hipFree(d_img_tmp);
            if (d_img) (void)hipFree(d_img);
            d_img_tmp = nullptr;
            d_img = nullptr;
            if (hipMalloc(&d_img, img_bytes) != hipSuccess ||
                hipMalloc(&d_img_tmp, img_bytes) != hipSuccess) {
                if (d_img_tmp) (void)hipFree(d_img_tmp);
                if (d_img) (void)hipFree(d_img);
                d_img_tmp = nullptr;
                d_img = nullptr;
                img_cap_bytes = 0;
                return FELIX_HIP_ERR_RUNTIME;
            }
            img_cap_bytes = img_bytes;
        }
        if (img_bytes > pinned_cap_bytes) {
            if (h_pinned_img) (void)hipHostFree(h_pinned_img);
            h_pinned_img = nullptr;
            if (hipHostMalloc(&h_pinned_img, img_bytes, hipHostMallocDefault) != hipSuccess) {
                pinned_cap_bytes = 0;
                return FELIX_HIP_ERR_RUNTIME;
            }
            pinned_cap_bytes = img_bytes;
        }
        if (padded_bytes > padded_cap_bytes) {
            if (d_coeff_ref) (void)hipFree(d_coeff_ref);
            if (d_coeff_def) (void)hipFree(d_coeff_def);
            d_coeff_ref = nullptr;
            d_coeff_def = nullptr;
            cached_ref_ptr = nullptr;
            if (hipMalloc(&d_coeff_ref, padded_bytes) != hipSuccess ||
                hipMalloc(&d_coeff_def, padded_bytes) != hipSuccess) {
                padded_cap_bytes = 0;
                return FELIX_HIP_ERR_RUNTIME;
            }
            padded_cap_bytes = padded_bytes;
        }
        return FELIX_HIP_OK;
    }

    int ensureOutputBuffers(size_t num_ss, size_t elem_size) {
        if (num_ss <= ss_cap_count && elem_size == ss_cap_elem_size) {
            return FELIX_HIP_OK;
        }
        if (d_failed_count) (void)hipFree(d_failed_count);
        if (d_failed_list) (void)hipFree(d_failed_list);
        if (d_out_p) (void)hipFree(d_out_p);
        if (d_out_valid) (void)hipFree(d_out_valid);
        if (d_out_conv) (void)hipFree(d_out_conv);
        if (d_out_iter) (void)hipFree(d_out_iter);
        if (d_out_xtol) (void)hipFree(d_out_xtol);
        if (d_out_ftol) (void)hipFree(d_out_ftol);
        if (d_out_cost) (void)hipFree(d_out_cost);
        if (d_out_v) (void)hipFree(d_out_v);
        if (d_out_u) (void)hipFree(d_out_u);
        d_failed_count = nullptr;
        d_failed_list = nullptr;
        d_out_p = nullptr;
        d_out_valid = nullptr;
        d_out_conv = nullptr;
        d_out_iter = nullptr;
        d_out_xtol = nullptr;
        d_out_ftol = nullptr;
        d_out_cost = nullptr;
        d_out_v = nullptr;
        d_out_u = nullptr;
        ss_cap_count = 0;
        ss_cap_elem_size = 0;

        if (hipMalloc(&d_out_u, num_ss * elem_size) != hipSuccess ||
            hipMalloc(&d_out_v, num_ss * elem_size) != hipSuccess ||
            hipMalloc(&d_out_cost, num_ss * elem_size) != hipSuccess ||
            hipMalloc(&d_out_ftol, num_ss * elem_size) != hipSuccess ||
            hipMalloc(&d_out_xtol, num_ss * elem_size) != hipSuccess ||
            hipMalloc(&d_out_iter, num_ss * sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&d_out_conv, num_ss * sizeof(uint8_t)) != hipSuccess ||
            hipMalloc(&d_out_valid, num_ss * sizeof(uint8_t)) != hipSuccess ||
            hipMalloc(&d_out_p, 12 * num_ss * elem_size) != hipSuccess ||
            hipMalloc(&d_failed_list, num_ss * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(&d_failed_count, sizeof(uint32_t)) != hipSuccess) {
            return FELIX_HIP_ERR_RUNTIME;
        }
        ss_cap_count = num_ss;
        ss_cap_elem_size = elem_size;
        return FELIX_HIP_OK;
    }
};

namespace felix_hip {

template <typename T>
__global__ void smokeAddKernel(
    const T* __restrict__ lhs,
    const T* __restrict__ rhs,
    T* __restrict__ out,
    size_t count
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        out[idx] = lhs[idx] + rhs[idx];
    }
}

template <typename T>
int smokeAddImpl(const T* lhs, const T* rhs, T* out, size_t count) {
    if (count == 0) {
        return FELIX_HIP_OK;
    }
    if (lhs == nullptr || rhs == nullptr || out == nullptr) {
        return FELIX_HIP_ERR_INVALID_ARG;
    }
    const size_t bytes = count * sizeof(T);
    T* d_lhs = nullptr;
    T* d_rhs = nullptr;
    T* d_out = nullptr;

    if (hipMalloc(&d_lhs, bytes) != hipSuccess) {
        return FELIX_HIP_ERR_RUNTIME;
    }
    if (hipMalloc(&d_rhs, bytes) != hipSuccess) {
        (void)hipFree(d_lhs);
        return FELIX_HIP_ERR_RUNTIME;
    }
    if (hipMalloc(&d_out, bytes) != hipSuccess) {
        (void)hipFree(d_rhs);
        (void)hipFree(d_lhs);
        return FELIX_HIP_ERR_RUNTIME;
    }

    int status = FELIX_HIP_OK;
    if (hipMemcpy(d_lhs, lhs, bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_rhs, rhs, bytes, hipMemcpyHostToDevice) != hipSuccess) {
        status = FELIX_HIP_ERR_RUNTIME;
    }

    if (status == FELIX_HIP_OK) {
        const unsigned int block_size = 256;
        const unsigned int grid_size =
            static_cast<unsigned int>((count + block_size - 1) / block_size);
        hipLaunchKernelGGL(
            smokeAddKernel<T>,
            dim3(grid_size),
            dim3(block_size),
            0,
            0,
            d_lhs,
            d_rhs,
            d_out,
            count
        );
        if (hipGetLastError() != hipSuccess ||
            hipDeviceSynchronize() != hipSuccess ||
            hipMemcpy(out, d_out, bytes, hipMemcpyDeviceToHost) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }
    }

    (void)hipFree(d_out);
    (void)hipFree(d_rhs);
    (void)hipFree(d_lhs);
    return status;
}

template <typename T>
int smokeFftImpl(size_t rows, size_t cols, const T* input, T* roundtrip_out) {
    if (rows == 0 || cols == 0 || input == nullptr || roundtrip_out == nullptr) {
        return FELIX_HIP_ERR_INVALID_ARG;
    }
    using Traits = HipFftTraits<T>;
    using Complex = typename Traits::Complex;

    const size_t real_count = rows * cols;
    const size_t freq_cols = cols / 2 + 1;
    const size_t freq_count = rows * freq_cols;

    T* d_in = nullptr;
    Complex* d_freq = nullptr;
    T* d_out = nullptr;

    if (hipMalloc(&d_in, real_count * sizeof(T)) != hipSuccess) {
        return FELIX_HIP_ERR_RUNTIME;
    }
    if (hipMalloc(&d_freq, freq_count * sizeof(Complex)) != hipSuccess) {
        (void)hipFree(d_in);
        return FELIX_HIP_ERR_RUNTIME;
    }
    if (hipMalloc(&d_out, real_count * sizeof(T)) != hipSuccess) {
        (void)hipFree(d_freq);
        (void)hipFree(d_in);
        return FELIX_HIP_ERR_RUNTIME;
    }

    int status = FELIX_HIP_OK;
    hipfftHandle plan_fwd = 0;
    hipfftHandle plan_inv = 0;
    bool has_fwd = false;
    bool has_inv = false;

    int dims[2] = { static_cast<int>(rows), static_cast<int>(cols) };
    if (hipMemcpy(d_in, input, real_count * sizeof(T), hipMemcpyHostToDevice) != hipSuccess) {
        status = FELIX_HIP_ERR_RUNTIME;
    }
    if (status == FELIX_HIP_OK) {
        if (hipfftPlanMany(
                &plan_fwd,
                2,
                dims,
                nullptr,
                1,
                static_cast<int>(real_count),
                nullptr,
                1,
                static_cast<int>(freq_count),
                Traits::kR2C,
                1
            ) != HIPFFT_SUCCESS) {
            status = FELIX_HIP_ERR_FFT;
        } else {
            has_fwd = true;
        }
    }
    if (status == FELIX_HIP_OK) {
        if (hipfftPlanMany(
                &plan_inv,
                2,
                dims,
                nullptr,
                1,
                static_cast<int>(freq_count),
                nullptr,
                1,
                static_cast<int>(real_count),
                Traits::kC2R,
                1
            ) != HIPFFT_SUCCESS) {
            status = FELIX_HIP_ERR_FFT;
        } else {
            has_inv = true;
        }
    }
    if (status == FELIX_HIP_OK) {
        if (Traits::execR2C(plan_fwd, d_in, d_freq) != HIPFFT_SUCCESS ||
            Traits::execC2R(plan_inv, d_freq, d_out) != HIPFFT_SUCCESS) {
            status = FELIX_HIP_ERR_FFT;
        }
    }
    if (status == FELIX_HIP_OK) {
        if (hipDeviceSynchronize() != hipSuccess ||
            hipMemcpy(
                roundtrip_out,
                d_out,
                real_count * sizeof(T),
                hipMemcpyDeviceToHost
            ) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }
    }

    if (has_inv) (void)hipfftDestroy(plan_inv);
    if (has_fwd) (void)hipfftDestroy(plan_fwd);
    (void)hipFree(d_out);
    (void)hipFree(d_freq);
    (void)hipFree(d_in);
    return status;
}

template <typename T>
int gaussianFilterHostImpl(
    size_t width,
    size_t height,
    int32_t kernel_size,
    double sigma,
    const T* img_in,
    T* img_out
) {
    if (width == 0 || height == 0 || img_in == nullptr || img_out == nullptr) {
        return FELIX_HIP_ERR_INVALID_ARG;
    }
    const size_t img_bytes = width * height * sizeof(T);
    if (kernel_size <= 1) {
        std::memcpy(img_out, img_in, img_bytes);
        return FELIX_HIP_OK;
    }
    T* d_img = nullptr;
    T* d_tmp = nullptr;
    if (hipMalloc(&d_img, img_bytes) != hipSuccess ||
        hipMalloc(&d_tmp, img_bytes) != hipSuccess) {
        if (d_tmp) (void)hipFree(d_tmp);
        if (d_img) (void)hipFree(d_img);
        return FELIX_HIP_ERR_RUNTIME;
    }
    int status = FELIX_HIP_OK;
    if (hipMemcpy(d_img, img_in, img_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        status = FELIX_HIP_ERR_RUNTIME;
    }
    if (status == FELIX_HIP_OK) {
        const hipError_t err = launchGaussianFilter<T>(
            d_img,
            d_tmp,
            static_cast<int>(width),
            static_cast<int>(height),
            static_cast<int>(kernel_size),
            sigma
        );
        if (err == hipErrorInvalidValue) {
            status = FELIX_HIP_ERR_INVALID_ARG;
        } else if (err != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }
    }
    if (status == FELIX_HIP_OK &&
        hipMemcpy(img_out, d_img, img_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
        status = FELIX_HIP_ERR_RUNTIME;
    }
    (void)hipFree(d_tmp);
    (void)hipFree(d_img);
    return status;
}

template <typename T>
int bsplinePrefilterHostImpl(
    size_t width,
    size_t height,
    const T* img_in,
    T* coeff_padded_out
) {
    if (width == 0 || height == 0 || img_in == nullptr || coeff_padded_out == nullptr) {
        return FELIX_HIP_ERR_INVALID_ARG;
    }
    const size_t img_bytes = width * height * sizeof(T);
    const size_t padded_bytes = (width + 4) * (height + 4) * sizeof(T);

    T* d_img = nullptr;
    T* d_coeff = nullptr;
    if (hipMalloc(&d_img, img_bytes) != hipSuccess) {
        return FELIX_HIP_ERR_RUNTIME;
    }
    if (hipMalloc(&d_coeff, padded_bytes) != hipSuccess) {
        (void)hipFree(d_img);
        return FELIX_HIP_ERR_RUNTIME;
    }

    int status = FELIX_HIP_OK;
    if (hipMemcpy(d_img, img_in, img_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        status = FELIX_HIP_ERR_RUNTIME;
    }
    if (status == FELIX_HIP_OK) {
        if (launchBsplinePrefilter<T>(
                d_img,
                d_coeff,
                static_cast<int>(width),
                static_cast<int>(height)
            ) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }
    }
    if (status == FELIX_HIP_OK) {
        if (hipDeviceSynchronize() != hipSuccess ||
            hipMemcpy(coeff_padded_out, d_coeff, padded_bytes, hipMemcpyDeviceToHost) !=
                hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }
    }

    (void)hipFree(d_coeff);
    (void)hipFree(d_img);
    return status;
}

template <typename T>
int uploadAndPrefilterPair(
    const T* img_ref,
    const T* img_def,
    int px_hori,
    int px_vert,
    int filter_kernel,
    double filter_sigma,
    int interp_routine,
    T** d_coeff_ref_out,
    T** d_coeff_def_out,
    double* h2d_ms_out = nullptr,
    double* bspline_ms_out = nullptr,
    FelixHipWorkspace* ws = nullptr
) {
    const size_t img_bytes = static_cast<size_t>(px_hori) * static_cast<size_t>(px_vert) * sizeof(T);
    const size_t padded_bytes = (interp_routine == FELIX_INTERP_HERMITE)
        ? (4ull * static_cast<size_t>(px_hori) * static_cast<size_t>(px_vert) * sizeof(T))
        : (static_cast<size_t>(px_hori + 4) * static_cast<size_t>(px_vert + 4) * sizeof(T));

    T* d_img = nullptr;
    T* d_img_tmp = nullptr;
    T* d_coeff_ref = nullptr;
    T* d_coeff_def = nullptr;
    bool skip_ref = false;

    if (ws != nullptr) {
        if (ws->ensureImageBuffers(img_bytes, padded_bytes) != FELIX_HIP_OK) {
            return FELIX_HIP_ERR_RUNTIME;
        }
        d_img = static_cast<T*>(ws->d_img);
        d_img_tmp = static_cast<T*>(ws->d_img_tmp);
        d_coeff_ref = static_cast<T*>(ws->d_coeff_ref);
        d_coeff_def = static_cast<T*>(ws->d_coeff_def);
        skip_ref = (ws->cached_ref_ptr == static_cast<const void*>(img_ref) &&
                    ws->cached_ref_hori == px_hori &&
                    ws->cached_ref_vert == px_vert &&
                    ws->cached_ref_elem_size == sizeof(T) &&
                    ws->cached_ref_filter_kernel == filter_kernel &&
                    ws->cached_ref_filter_sigma == filter_sigma &&
                    ws->cached_ref_interp_routine == interp_routine);
    } else {
        if (hipMalloc(&d_img, img_bytes) != hipSuccess ||
            (filter_kernel > 1 && hipMalloc(&d_img_tmp, img_bytes) != hipSuccess) ||
            hipMalloc(&d_coeff_ref, padded_bytes) != hipSuccess ||
            hipMalloc(&d_coeff_def, padded_bytes) != hipSuccess) {
            if (d_coeff_def) (void)hipFree(d_coeff_def);
            if (d_coeff_ref) (void)hipFree(d_coeff_ref);
            if (d_img_tmp) (void)hipFree(d_img_tmp);
            if (d_img) (void)hipFree(d_img);
            return FELIX_HIP_ERR_RUNTIME;
        }
    }

    const bool do_time = (bspline_ms_out != nullptr);
    double t_bs0 = 0.0;

    int status = FELIX_HIP_OK;
    if (!skip_ref) {
        const double t_h2d0 = felixHostNowMs();
        const void* src_ref = img_ref;
        if (ws != nullptr && ws->h_pinned_img != nullptr) {
            std::memcpy(ws->h_pinned_img, img_ref, img_bytes);
            src_ref = ws->h_pinned_img;
        }
        if (hipMemcpy(d_img, src_ref, img_bytes, hipMemcpyHostToDevice) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }
        if (h2d_ms_out != nullptr) *h2d_ms_out += (felixHostNowMs() - t_h2d0);

        if (status == FELIX_HIP_OK) {
            if (do_time) {
                (void)hipDeviceSynchronize();
                t_bs0 = felixHostNowMs();
            }
            if (filter_kernel > 1 &&
                launchGaussianFilter<T>(
                    d_img,
                    d_img_tmp,
                    px_hori,
                    px_vert,
                    filter_kernel,
                    filter_sigma
                ) != hipSuccess) {
                status = FELIX_HIP_ERR_RUNTIME;
            }
            if (status == FELIX_HIP_OK) {
                const hipError_t pre_err = (interp_routine == FELIX_INTERP_HERMITE)
                    ? launchHermitePrefilter<T>(d_img, d_coeff_ref, px_hori, px_vert)
                    : launchBsplinePrefilter<T>(d_img, d_coeff_ref, px_hori, px_vert);
                if (pre_err != hipSuccess) {
                    status = FELIX_HIP_ERR_RUNTIME;
                }
            }
            if (do_time && status == FELIX_HIP_OK) {
                (void)hipDeviceSynchronize();
                *bspline_ms_out += (felixHostNowMs() - t_bs0);
            }
        }
        if (status == FELIX_HIP_OK && ws != nullptr) {
            ws->cached_ref_ptr = static_cast<const void*>(img_ref);
            ws->cached_ref_hori = px_hori;
            ws->cached_ref_vert = px_vert;
            ws->cached_ref_elem_size = sizeof(T);
            ws->cached_ref_filter_kernel = filter_kernel;
            ws->cached_ref_filter_sigma = filter_sigma;
            ws->cached_ref_interp_routine = interp_routine;
        }
    }

    if (status == FELIX_HIP_OK) {
        const double t_h2d0 = felixHostNowMs();
        const void* src_def = img_def;
        if (ws != nullptr && ws->h_pinned_img != nullptr) {
            std::memcpy(ws->h_pinned_img, img_def, img_bytes);
            src_def = ws->h_pinned_img;
        }
        if (hipMemcpy(d_img, src_def, img_bytes, hipMemcpyHostToDevice) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }
        if (h2d_ms_out != nullptr) *h2d_ms_out += (felixHostNowMs() - t_h2d0);
    }

    if (status == FELIX_HIP_OK) {
        if (do_time) {
            (void)hipDeviceSynchronize();
            t_bs0 = felixHostNowMs();
        }
        if (filter_kernel > 1 &&
            launchGaussianFilter<T>(
                d_img,
                d_img_tmp,
                px_hori,
                px_vert,
                filter_kernel,
                filter_sigma
            ) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }
        if (status == FELIX_HIP_OK) {
            const hipError_t pre_err = (interp_routine == FELIX_INTERP_HERMITE)
                ? launchHermitePrefilter<T>(d_img, d_coeff_def, px_hori, px_vert)
                : launchBsplinePrefilter<T>(d_img, d_coeff_def, px_hori, px_vert);
            if (pre_err != hipSuccess) {
                status = FELIX_HIP_ERR_RUNTIME;
            }
        }
        if (do_time && status == FELIX_HIP_OK) {
            (void)hipDeviceSynchronize();
            *bspline_ms_out += (felixHostNowMs() - t_bs0);
        }
    }

    if (ws == nullptr) {
        if (d_img_tmp) (void)hipFree(d_img_tmp);
        (void)hipFree(d_img);
        if (status != FELIX_HIP_OK) {
            (void)hipFree(d_coeff_def);
            (void)hipFree(d_coeff_ref);
            return status;
        }
    } else if (status != FELIX_HIP_OK) {
        return status;
    }
    *d_coeff_ref_out = d_coeff_ref;
    *d_coeff_def_out = d_coeff_def;
    return FELIX_HIP_OK;
}

template <typename T, typename CLevelT, typename CCfgT>
int multiwindowHostImpl(
    const T* img_ref,
    const T* img_def,
    const CCfgT* cfg,
    const CLevelT* c_levels,
    size_t num_levels,
    T* finest_u_out,
    T* finest_v_out
) {
    if (img_ref == nullptr || img_def == nullptr || cfg == nullptr ||
        c_levels == nullptr || num_levels == 0 ||
        finest_u_out == nullptr || finest_v_out == nullptr) {
        return FELIX_HIP_ERR_INVALID_ARG;
    }

    T* d_coeff_ref = nullptr;
    T* d_coeff_def = nullptr;
    int status = uploadAndPrefilterPair<T>(
        img_ref,
        img_def,
        cfg->px_hori,
        cfg->px_vert,
        cfg->image_filter_kernel,
        static_cast<double>(cfg->image_filter_sigma),
        cfg->interp_routine,
        &d_coeff_ref,
        &d_coeff_def
    );
    if (status != FELIX_HIP_OK) {
        return status;
    }

    MwLevelHostDesc<T>* levels = static_cast<MwLevelHostDesc<T>*>(
        std::malloc(num_levels * sizeof(MwLevelHostDesc<T>))
    );
    if (levels == nullptr) {
        (void)hipFree(d_coeff_def);
        (void)hipFree(d_coeff_ref);
        return FELIX_HIP_ERR_RUNTIME;
    }
    for (size_t ii = 0; ii < num_levels; ++ii) {
        levels[ii] = MwLevelHostDesc<T>{
            c_levels[ii].num_ss,
            c_levels[ii].grid_nx,
            c_levels[ii].grid_ny,
            c_levels[ii].step,
            c_levels[ii].ss_size,
            c_levels[ii].search_area,
            c_levels[ii].coords,
            c_levels[ii].active_ss,
            c_levels[ii].mask,
            c_levels[ii].seed_count,
            c_levels[ii].seed_idx,
        };
    }

    T* d_finest_u = nullptr;
    T* d_finest_v = nullptr;
    T* d_finest_coords = nullptr;
    uint8_t* d_finest_active = nullptr;

    status = runMultiwindowOnDevice<T>(
        d_coeff_ref,
        d_coeff_def,
        cfg->px_hori,
        cfg->px_vert,
        cfg->interp_routine,
        levels,
        num_levels,
        cfg->fft_filter != 0,
        cfg->fft_filter_threshold,
        cfg->fft_filter_radius,
        cfg->fft_filter_corr_power,
        &d_finest_u,
        &d_finest_v,
        &d_finest_coords,
        &d_finest_active,
        nullptr,
        nullptr,
        nullptr,
        cfg->fft_use_f32 != 0
    );
    std::free(levels);

    const size_t finest_num = c_levels[num_levels - 1].num_ss;
    if (status == FELIX_HIP_OK && finest_num > 0) {
        if (hipDeviceSynchronize() != hipSuccess ||
            hipMemcpy(finest_u_out, d_finest_u, finest_num * sizeof(T), hipMemcpyDeviceToHost) !=
                hipSuccess ||
            hipMemcpy(finest_v_out, d_finest_v, finest_num * sizeof(T), hipMemcpyDeviceToHost) !=
                hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }
    }

    if (d_finest_active) (void)hipFree(d_finest_active);
    if (d_finest_coords) (void)hipFree(d_finest_coords);
    if (d_finest_v) (void)hipFree(d_finest_v);
    if (d_finest_u) (void)hipFree(d_finest_u);
    (void)hipFree(d_coeff_def);
    (void)hipFree(d_coeff_ref);
    return status;
}

template <typename SrcT, typename DstT>
__global__ void castArrayKernel(
    const SrcT* __restrict__ src,
    DstT* __restrict__ dst,
    size_t count
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = static_cast<DstT>(src[idx]);
    }
}

template <typename InterpT, typename SolverT, typename CLevelT, typename CCfgT, typename CResT>
int rasterPipelineImpl(
    const InterpT* img_ref,
    const InterpT* img_def,
    const CCfgT* cfg,
    const CLevelT* c_levels,
    size_t num_levels,
    bool do_repair,
    const uint8_t* finest_neigh_count,
    const int32_t* finest_neigh,
    CResT* results_out
) {
    if (img_ref == nullptr || img_def == nullptr || cfg == nullptr ||
        c_levels == nullptr || num_levels == 0 || results_out == nullptr) {
        return FELIX_HIP_ERR_INVALID_ARG;
    }
    const size_t num_ss = c_levels[num_levels - 1].num_ss;
    if (num_ss == 0) {
        return FELIX_HIP_OK;
    }
    const size_t shared_bytes =
        4ull * static_cast<size_t>(cfg->ss_size) *
        static_cast<size_t>(cfg->ss_size) * sizeof(SolverT);
    if (shared_bytes > 48ull * 1024ull) {
        return FELIX_HIP_ERR_UNSUPPORTED;
    }

    const double t_pipe0 = felixHostNowMs();
    FelixHipTimings* tm = results_out->timings;
    FelixHipWorkspace* ws = results_out->workspace;
    if (tm != nullptr) {
        *tm = FelixHipTimings{};
    }

    // 1-2. Upload images and compute B-spline coefficients on-device.
    InterpT* d_coeff_ref = nullptr;
    InterpT* d_coeff_def = nullptr;
    int status = uploadAndPrefilterPair<InterpT>(
        img_ref,
        img_def,
        cfg->px_hori,
        cfg->px_vert,
        cfg->image_filter_kernel,
        static_cast<double>(cfg->image_filter_sigma),
        cfg->interp_routine,
        &d_coeff_ref,
        &d_coeff_def,
        tm != nullptr ? &tm->h2d_ms : nullptr,
        tm != nullptr ? &tm->bspline_ms : nullptr,
        ws
    );
    if (status != FELIX_HIP_OK) {
        return status;
    }

    InterpT* d_init_u = nullptr;
    InterpT* d_init_v = nullptr;
    InterpT* d_coords = nullptr;
    uint8_t* d_active = nullptr;
    bool used_temporal_seed = false;

    if (ws != nullptr && cfg->temporal_seeding != 0 && ws->has_temporal_seed &&
        ws->temporal_ss_count == num_ss &&
        ws->temporal_elem_size == sizeof(InterpT) &&
        ws->cached_ref_ptr == static_cast<const void*>(img_ref)) {
        d_init_u = static_cast<InterpT*>(ws->d_prev_u);
        d_init_v = static_cast<InterpT*>(ws->d_prev_v);
        d_coords = static_cast<InterpT*>(ws->d_finest_coords);
        d_active = ws->d_finest_active;
        used_temporal_seed = true;
    } else {
        // 3. Multiwindow hipFFT initial guess on-device.
        MwLevelHostDesc<InterpT>* levels = static_cast<MwLevelHostDesc<InterpT>*>(
            std::malloc(num_levels * sizeof(MwLevelHostDesc<InterpT>))
        );
        if (levels == nullptr) {
            if (ws == nullptr) {
                (void)hipFree(d_coeff_def);
                (void)hipFree(d_coeff_ref);
            }
            return FELIX_HIP_ERR_RUNTIME;
        }
        for (size_t ii = 0; ii < num_levels; ++ii) {
            levels[ii] = MwLevelHostDesc<InterpT>{
                c_levels[ii].num_ss,
                c_levels[ii].grid_nx,
                c_levels[ii].grid_ny,
                c_levels[ii].step,
                c_levels[ii].ss_size,
                c_levels[ii].search_area,
                c_levels[ii].coords,
                c_levels[ii].active_ss,
                c_levels[ii].mask,
                c_levels[ii].seed_count,
                c_levels[ii].seed_idx,
            };
        }

        status = runMultiwindowOnDevice<InterpT>(
            d_coeff_ref,
            d_coeff_def,
            cfg->px_hori,
            cfg->px_vert,
            cfg->interp_routine,
            levels,
            num_levels,
            cfg->fft_filter != 0,
            static_cast<InterpT>(cfg->fft_filter_threshold),
            cfg->fft_filter_radius,
            static_cast<InterpT>(cfg->fft_filter_corr_power),
            &d_init_u,
            &d_init_v,
            &d_coords,
            &d_active,
            tm != nullptr ? &tm->fft_plan_ms : nullptr,
            tm != nullptr ? &tm->fft_exec_ms : nullptr,
            ws != nullptr ? &ws->plan_cache : nullptr,
            cfg->fft_use_f32 != 0
        );
        std::free(levels);
    }

    // 4. Allocate device result arrays and run .raster_gpu.
    SolverT* d_out_u = nullptr;
    SolverT* d_out_v = nullptr;
    SolverT* d_out_cost = nullptr;
    SolverT* d_out_ftol = nullptr;
    SolverT* d_out_xtol = nullptr;
    int32_t* d_out_iter = nullptr;
    uint8_t* d_out_conv = nullptr;
    uint8_t* d_out_valid = nullptr;
    SolverT* d_out_p = nullptr;
    uint32_t* d_failed_list = nullptr;
    uint32_t* d_failed_count = nullptr;

    if (status == FELIX_HIP_OK) {
        if (ws != nullptr) {
            if (ws->ensureOutputBuffers(num_ss, sizeof(SolverT)) != FELIX_HIP_OK) {
                status = FELIX_HIP_ERR_RUNTIME;
            } else {
                d_out_u = static_cast<SolverT*>(ws->d_out_u);
                d_out_v = static_cast<SolverT*>(ws->d_out_v);
                d_out_cost = static_cast<SolverT*>(ws->d_out_cost);
                d_out_ftol = static_cast<SolverT*>(ws->d_out_ftol);
                d_out_xtol = static_cast<SolverT*>(ws->d_out_xtol);
                d_out_iter = ws->d_out_iter;
                d_out_conv = ws->d_out_conv;
                d_out_valid = ws->d_out_valid;
                d_out_p = static_cast<SolverT*>(ws->d_out_p);
                d_failed_list = ws->d_failed_list;
                d_failed_count = ws->d_failed_count;
            }
        } else if (hipMalloc(&d_out_u, num_ss * sizeof(SolverT)) != hipSuccess ||
            hipMalloc(&d_out_v, num_ss * sizeof(SolverT)) != hipSuccess ||
            hipMalloc(&d_out_cost, num_ss * sizeof(SolverT)) != hipSuccess ||
            hipMalloc(&d_out_ftol, num_ss * sizeof(SolverT)) != hipSuccess ||
            hipMalloc(&d_out_xtol, num_ss * sizeof(SolverT)) != hipSuccess ||
            hipMalloc(&d_out_iter, num_ss * sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&d_out_conv, num_ss * sizeof(uint8_t)) != hipSuccess ||
            hipMalloc(&d_out_valid, num_ss * sizeof(uint8_t)) != hipSuccess ||
            hipMalloc(&d_out_p, 12 * num_ss * sizeof(SolverT)) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }
    }

    if (status == FELIX_HIP_OK && do_repair) {
        if (ws != nullptr) {
            if (hipMemset(d_failed_count, 0, sizeof(uint32_t)) != hipSuccess) {
                status = FELIX_HIP_ERR_RUNTIME;
            }
        } else if (hipMalloc(&d_failed_list, num_ss * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(&d_failed_count, sizeof(uint32_t)) != hipSuccess ||
            hipMemset(d_failed_count, 0, sizeof(uint32_t)) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }
    }

    const unsigned int wg_size = 64u;
    const int raster_max_iter = (cfg->max_iter < 15) ? cfg->max_iter : 15;
    const size_t num_params = (cfg->shape_func == FELIX_SHAPE_RIGID)
        ? 2ull
        : ((cfg->shape_func == FELIX_SHAPE_QUAD) ? 12ull : 6ull);

    if (status == FELIX_HIP_OK) {
        double t_icgn0 = 0.0;
        if (tm != nullptr) {
            (void)hipDeviceSynchronize();
            t_icgn0 = felixHostNowMs();
        }
        const size_t chunk = (cfg->gpu_chunk_size > 0)
            ? static_cast<size_t>(cfg->gpu_chunk_size)
            : num_ss;
        for (size_t offset = 0; offset < num_ss; offset += chunk) {
            const size_t batch = (offset + chunk < num_ss)
                ? chunk
                : (num_ss - offset);
            if (cfg->shape_func == FELIX_SHAPE_RIGID) {
                hipLaunchKernelGGL(
                    (rasterIcgnKernel<InterpT, SolverT, 2>),
                    dim3(static_cast<unsigned int>(batch)),
                    dim3(wg_size),
                    shared_bytes,
                    0,
                    d_coeff_ref,
                    d_coeff_def,
                    cfg->px_hori,
                    cfg->px_vert,
                    cfg->interp_routine,
                    cfg->corr_crit,
                    cfg->optimizer,
                    d_coords,
                    d_active,
                    d_init_u,
                    d_init_v,
                    offset,
                    num_ss,
                    cfg->ss_size,
                    raster_max_iter,
                    cfg->precision,
                    cfg->threshold,
                    cfg->out_of_frame_policy,
                    d_out_u,
                    d_out_v,
                    d_out_cost,
                    d_out_ftol,
                    d_out_xtol,
                    d_out_iter,
                    d_out_conv,
                    d_out_valid,
                    d_out_p,
                    do_repair ? d_failed_list : nullptr,
                    do_repair ? d_failed_count : nullptr
                );
            } else if (cfg->shape_func == FELIX_SHAPE_QUAD) {
                hipLaunchKernelGGL(
                    (rasterIcgnKernel<InterpT, SolverT, 12>),
                    dim3(static_cast<unsigned int>(batch)),
                    dim3(wg_size),
                    shared_bytes,
                    0,
                    d_coeff_ref,
                    d_coeff_def,
                    cfg->px_hori,
                    cfg->px_vert,
                    cfg->interp_routine,
                    cfg->corr_crit,
                    cfg->optimizer,
                    d_coords,
                    d_active,
                    d_init_u,
                    d_init_v,
                    offset,
                    num_ss,
                    cfg->ss_size,
                    raster_max_iter,
                    cfg->precision,
                    cfg->threshold,
                    cfg->out_of_frame_policy,
                    d_out_u,
                    d_out_v,
                    d_out_cost,
                    d_out_ftol,
                    d_out_xtol,
                    d_out_iter,
                    d_out_conv,
                    d_out_valid,
                    d_out_p,
                    do_repair ? d_failed_list : nullptr,
                    do_repair ? d_failed_count : nullptr
                );
            } else {
                hipLaunchKernelGGL(
                    (rasterIcgnKernel<InterpT, SolverT, 6>),
                    dim3(static_cast<unsigned int>(batch)),
                    dim3(wg_size),
                    shared_bytes,
                    0,
                    d_coeff_ref,
                    d_coeff_def,
                    cfg->px_hori,
                    cfg->px_vert,
                    cfg->interp_routine,
                    cfg->corr_crit,
                    cfg->optimizer,
                    d_coords,
                    d_active,
                    d_init_u,
                    d_init_v,
                    offset,
                    num_ss,
                    cfg->ss_size,
                    raster_max_iter,
                    cfg->precision,
                    cfg->threshold,
                    cfg->out_of_frame_policy,
                    d_out_u,
                    d_out_v,
                    d_out_cost,
                    d_out_ftol,
                    d_out_xtol,
                    d_out_iter,
                    d_out_conv,
                    d_out_valid,
                    d_out_p,
                    do_repair ? d_failed_list : nullptr,
                    do_repair ? d_failed_count : nullptr
                );
            }
            if (hipGetLastError() != hipSuccess) {
                status = FELIX_HIP_ERR_RUNTIME;
                break;
            }
            if (chunk < num_ss && hipStreamSynchronize(0) != hipSuccess) {
                status = FELIX_HIP_ERR_RUNTIME;
                break;
            }
        }
        if (tm != nullptr && status == FELIX_HIP_OK) {
            (void)hipDeviceSynchronize();
            tm->icgn_ms = felixHostNowMs() - t_icgn0;
        }
    }

    // 5. Sparse wavefront repair (.raster_repair_gpu) sized only to compacted failed subsets.
    if (status == FELIX_HIP_OK && do_repair &&
        finest_neigh_count != nullptr && finest_neigh != nullptr) {
        double t_rep0 = 0.0;
        if (tm != nullptr) {
            (void)hipDeviceSynchronize();
            t_rep0 = felixHostNowMs();
        }
        uint32_t host_failed_count = 0;
        if (hipMemcpy(
                &host_failed_count,
                d_failed_count,
                sizeof(uint32_t),
                hipMemcpyDeviceToHost
            ) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }

        if (status == FELIX_HIP_OK && host_failed_count > 0) {
            uint8_t* d_neigh_count = nullptr;
            int32_t* d_neigh = nullptr;
            uint8_t* d_tried_mask = nullptr;
            uint32_t* d_wave_ss = nullptr;
            uint32_t* d_wave_nb = nullptr;
            uint32_t* d_wave_len = nullptr;
            uint32_t* d_recovered = nullptr;
            const bool repair_owned = (ws == nullptr);

            if (!repair_owned) {
                if (ws->ensureRepairBuffers(num_ss) != FELIX_HIP_OK) {
                    status = FELIX_HIP_ERR_RUNTIME;
                } else {
                    d_neigh_count = ws->d_neigh_count;
                    d_neigh = ws->d_neigh;
                    d_tried_mask = ws->d_tried_mask;
                    d_wave_ss = ws->d_wave_ss;
                    d_wave_nb = ws->d_wave_nb;
                    d_wave_len = ws->d_wave_len;
                    d_recovered = ws->d_recovered;
                }
            } else if (hipMalloc(&d_neigh_count, num_ss * sizeof(uint8_t)) != hipSuccess ||
                hipMalloc(&d_neigh, 4 * num_ss * sizeof(int32_t)) != hipSuccess ||
                hipMalloc(&d_tried_mask, num_ss * sizeof(uint8_t)) != hipSuccess ||
                hipMalloc(&d_wave_ss, host_failed_count * sizeof(uint32_t)) != hipSuccess ||
                hipMalloc(&d_wave_nb, host_failed_count * sizeof(uint32_t)) != hipSuccess ||
                hipMalloc(&d_wave_len, sizeof(uint32_t)) != hipSuccess ||
                hipMalloc(&d_recovered, sizeof(uint32_t)) != hipSuccess) {
                status = FELIX_HIP_ERR_RUNTIME;
            }

            if (status == FELIX_HIP_OK && (
                hipMemcpy(
                    d_neigh_count,
                    finest_neigh_count,
                    num_ss * sizeof(uint8_t),
                    hipMemcpyHostToDevice
                ) != hipSuccess ||
                hipMemcpy(
                    d_neigh,
                    finest_neigh,
                    4 * num_ss * sizeof(int32_t),
                    hipMemcpyHostToDevice
                ) != hipSuccess ||
                hipMemset(d_tried_mask, 0, num_ss * sizeof(uint8_t)) != hipSuccess)) {
                status = FELIX_HIP_ERR_RUNTIME;
            }

            const unsigned int wb_threads = 256u;
            const unsigned int wb_grid =
                (host_failed_count + wb_threads - 1u) / wb_threads;

            while (status == FELIX_HIP_OK) {
                if (hipMemset(d_wave_len, 0, sizeof(uint32_t)) != hipSuccess ||
                    hipMemset(d_recovered, 0, sizeof(uint32_t)) != hipSuccess) {
                    status = FELIX_HIP_ERR_RUNTIME;
                    break;
                }

                hipLaunchKernelGGL(
                    (buildRepairWaveKernel<InterpT, SolverT>),
                    dim3(wb_grid),
                    dim3(wb_threads),
                    0,
                    0,
                    d_failed_list,
                    host_failed_count,
                    d_coords,
                    d_active,
                    d_neigh_count,
                    d_neigh,
                    d_out_valid,
                    d_out_cost,
                    d_out_u,
                    d_out_v,
                    d_tried_mask,
                    cfg->px_hori,
                    cfg->px_vert,
                    cfg->ss_size,
                    cfg->out_of_frame_policy,
                    d_wave_ss,
                    d_wave_nb,
                    d_wave_len
                );
                if (hipGetLastError() != hipSuccess) {
                    status = FELIX_HIP_ERR_RUNTIME;
                    break;
                }

                uint32_t host_wave_len = 0;
                if (hipMemcpy(
                        &host_wave_len,
                        d_wave_len,
                        sizeof(uint32_t),
                        hipMemcpyDeviceToHost
                    ) != hipSuccess) {
                    status = FELIX_HIP_ERR_RUNTIME;
                    break;
                }
                if (host_wave_len == 0) {
                    break;
                }

                if (cfg->shape_func == FELIX_SHAPE_RIGID) {
                    hipLaunchKernelGGL(
                        (sparseRepairIcgnKernel<InterpT, SolverT, 2>),
                        dim3(host_wave_len),
                        dim3(wg_size),
                        shared_bytes,
                        0,
                        d_coeff_ref,
                        d_coeff_def,
                        cfg->px_hori,
                        cfg->px_vert,
                        cfg->interp_routine,
                        cfg->corr_crit,
                        cfg->optimizer,
                        d_coords,
                        d_wave_ss,
                        d_wave_nb,
                        host_wave_len,
                        cfg->ss_size,
                        cfg->max_iter,
                        cfg->precision,
                        cfg->threshold,
                        d_out_u,
                        d_out_v,
                        d_out_cost,
                        d_out_ftol,
                        d_out_xtol,
                        d_out_iter,
                        d_out_conv,
                        d_out_valid,
                        d_out_p,
                        d_recovered
                    );
                } else if (cfg->shape_func == FELIX_SHAPE_QUAD) {
                    hipLaunchKernelGGL(
                        (sparseRepairIcgnKernel<InterpT, SolverT, 12>),
                        dim3(host_wave_len),
                        dim3(wg_size),
                        shared_bytes,
                        0,
                        d_coeff_ref,
                        d_coeff_def,
                        cfg->px_hori,
                        cfg->px_vert,
                        cfg->interp_routine,
                        cfg->corr_crit,
                        cfg->optimizer,
                        d_coords,
                        d_wave_ss,
                        d_wave_nb,
                        host_wave_len,
                        cfg->ss_size,
                        cfg->max_iter,
                        cfg->precision,
                        cfg->threshold,
                        d_out_u,
                        d_out_v,
                        d_out_cost,
                        d_out_ftol,
                        d_out_xtol,
                        d_out_iter,
                        d_out_conv,
                        d_out_valid,
                        d_out_p,
                        d_recovered
                    );
                } else {
                    hipLaunchKernelGGL(
                        (sparseRepairIcgnKernel<InterpT, SolverT, 6>),
                        dim3(host_wave_len),
                        dim3(wg_size),
                        shared_bytes,
                        0,
                        d_coeff_ref,
                        d_coeff_def,
                        cfg->px_hori,
                        cfg->px_vert,
                        cfg->interp_routine,
                        cfg->corr_crit,
                        cfg->optimizer,
                        d_coords,
                        d_wave_ss,
                        d_wave_nb,
                        host_wave_len,
                        cfg->ss_size,
                        cfg->max_iter,
                        cfg->precision,
                        cfg->threshold,
                        d_out_u,
                        d_out_v,
                        d_out_cost,
                        d_out_ftol,
                        d_out_xtol,
                        d_out_iter,
                        d_out_conv,
                        d_out_valid,
                        d_out_p,
                        d_recovered
                    );
                }
                if (hipGetLastError() != hipSuccess) {
                    status = FELIX_HIP_ERR_RUNTIME;
                    break;
                }

                uint32_t host_recovered = 0;
                if (hipMemcpy(
                        &host_recovered,
                        d_recovered,
                        sizeof(uint32_t),
                        hipMemcpyDeviceToHost
                    ) != hipSuccess) {
                    status = FELIX_HIP_ERR_RUNTIME;
                    break;
                }
                if (host_recovered == 0) {
                    break;
                }
            }

            if (repair_owned) {
                if (d_recovered) (void)hipFree(d_recovered);
                if (d_wave_len) (void)hipFree(d_wave_len);
                if (d_wave_nb) (void)hipFree(d_wave_nb);
                if (d_wave_ss) (void)hipFree(d_wave_ss);
                if (d_tried_mask) (void)hipFree(d_tried_mask);
                if (d_neigh) (void)hipFree(d_neigh);
                if (d_neigh_count) (void)hipFree(d_neigh_count);
            }
        }
        if (tm != nullptr && status == FELIX_HIP_OK) {
            (void)hipDeviceSynchronize();
            tm->repair_ms = felixHostNowMs() - t_rep0;
        }
    }

    // 6. Download final results back to host memory in one shot.
    if (status == FELIX_HIP_OK) {
        const double t_d2h0 = felixHostNowMs();
        if (hipDeviceSynchronize() != hipSuccess ||
            hipMemcpy(results_out->u, d_out_u, num_ss * sizeof(SolverT), hipMemcpyDeviceToHost) !=
                hipSuccess ||
            hipMemcpy(results_out->v, d_out_v, num_ss * sizeof(SolverT), hipMemcpyDeviceToHost) !=
                hipSuccess ||
            hipMemcpy(results_out->cost, d_out_cost, num_ss * sizeof(SolverT), hipMemcpyDeviceToHost) !=
                hipSuccess ||
            hipMemcpy(results_out->ftol, d_out_ftol, num_ss * sizeof(SolverT), hipMemcpyDeviceToHost) !=
                hipSuccess ||
            hipMemcpy(results_out->xtol, d_out_xtol, num_ss * sizeof(SolverT), hipMemcpyDeviceToHost) !=
                hipSuccess ||
            hipMemcpy(
                results_out->iter,
                d_out_iter,
                num_ss * sizeof(int32_t),
                hipMemcpyDeviceToHost
            ) != hipSuccess ||
            hipMemcpy(
                results_out->converged,
                d_out_conv,
                num_ss * sizeof(uint8_t),
                hipMemcpyDeviceToHost
            ) != hipSuccess ||
            hipMemcpy(
                results_out->valid_match,
                d_out_valid,
                num_ss * sizeof(uint8_t),
                hipMemcpyDeviceToHost
            ) != hipSuccess ||
            hipMemcpy(
                results_out->p,
                d_out_p,
                num_params * num_ss * sizeof(SolverT),
                hipMemcpyDeviceToHost
            ) != hipSuccess) {
            status = FELIX_HIP_ERR_RUNTIME;
        }
        if (tm != nullptr && status == FELIX_HIP_OK) {
            tm->d2h_ms = felixHostNowMs() - t_d2h0;
        }
    }
    if (tm != nullptr) {
        tm->total_ms = felixHostNowMs() - t_pipe0;
    }

    // Save converged u/v and finest coords/active in workspace for temporal seeding.
    if (status == FELIX_HIP_OK && ws != nullptr && cfg->temporal_seeding != 0) {
        if (!used_temporal_seed) {
            if (ws->d_finest_active) (void)hipFree(ws->d_finest_active);
            if (ws->d_finest_coords) (void)hipFree(ws->d_finest_coords);
            if (ws->d_prev_v) (void)hipFree(ws->d_prev_v);
            if (ws->d_prev_u) (void)hipFree(ws->d_prev_u);
            ws->d_prev_u = d_init_u;
            ws->d_prev_v = d_init_v;
            ws->d_finest_coords = d_coords;
            ws->d_finest_active = d_active;
            ws->temporal_ss_count = num_ss;
            ws->temporal_elem_size = sizeof(InterpT);
            ws->has_temporal_seed = true;
            d_init_u = nullptr;
            d_init_v = nullptr;
            d_coords = nullptr;
            d_active = nullptr;
        }
        if constexpr (sizeof(InterpT) == sizeof(SolverT)) {
            (void)hipMemcpy(
                ws->d_prev_u,
                d_out_u,
                num_ss * sizeof(InterpT),
                hipMemcpyDeviceToDevice
            );
            (void)hipMemcpy(
                ws->d_prev_v,
                d_out_v,
                num_ss * sizeof(InterpT),
                hipMemcpyDeviceToDevice
            );
        } else {
            const unsigned int c_threads = 256u;
            const unsigned int c_grid =
                static_cast<unsigned int>((num_ss + c_threads - 1u) / c_threads);
            hipLaunchKernelGGL(
                (castArrayKernel<SolverT, InterpT>),
                dim3(c_grid),
                dim3(c_threads),
                0,
                0,
                d_out_u,
                static_cast<InterpT*>(ws->d_prev_u),
                num_ss
            );
            hipLaunchKernelGGL(
                (castArrayKernel<SolverT, InterpT>),
                dim3(c_grid),
                dim3(c_threads),
                0,
                0,
                d_out_v,
                static_cast<InterpT*>(ws->d_prev_v),
                num_ss
            );
        }
    }

    if (ws == nullptr) {
        if (d_failed_count) (void)hipFree(d_failed_count);
        if (d_failed_list) (void)hipFree(d_failed_list);
        if (d_out_p) (void)hipFree(d_out_p);
        if (d_out_valid) (void)hipFree(d_out_valid);
        if (d_out_conv) (void)hipFree(d_out_conv);
        if (d_out_iter) (void)hipFree(d_out_iter);
        if (d_out_xtol) (void)hipFree(d_out_xtol);
        if (d_out_ftol) (void)hipFree(d_out_ftol);
        if (d_out_cost) (void)hipFree(d_out_cost);
        if (d_out_v) (void)hipFree(d_out_v);
        if (d_out_u) (void)hipFree(d_out_u);
    }
    if (!used_temporal_seed) {
        if (d_active) (void)hipFree(d_active);
        if (d_coords) (void)hipFree(d_coords);
        if (d_init_v) (void)hipFree(d_init_v);
        if (d_init_u) (void)hipFree(d_init_u);
    }
    if (ws == nullptr) {
        (void)hipFree(d_coeff_def);
        (void)hipFree(d_coeff_ref);
    }
    return status;
}

}  // namespace felix_hip

extern "C" {

int felix_hip_smoke_add_f32(
    const float* lhs,
    const float* rhs,
    float* out,
    size_t count
) {
    return felix_hip::smokeAddImpl<float>(lhs, rhs, out, count);
}

int felix_hip_smoke_add_f64(
    const double* lhs,
    const double* rhs,
    double* out,
    size_t count
) {
    return felix_hip::smokeAddImpl<double>(lhs, rhs, out, count);
}

int felix_hip_smoke_fft_f32(
    size_t rows,
    size_t cols,
    const float* input,
    float* roundtrip_out
) {
    return felix_hip::smokeFftImpl<float>(rows, cols, input, roundtrip_out);
}

int felix_hip_smoke_fft_f64(
    size_t rows,
    size_t cols,
    const double* input,
    double* roundtrip_out
) {
    return felix_hip::smokeFftImpl<double>(rows, cols, input, roundtrip_out);
}

int felix_hip_gaussian_filter_f32(
    size_t width,
    size_t height,
    int32_t kernel_size,
    double sigma,
    const float* img_in,
    float* img_out
) {
    return felix_hip::gaussianFilterHostImpl<float>(
        width,
        height,
        kernel_size,
        sigma,
        img_in,
        img_out
    );
}

int felix_hip_gaussian_filter_f64(
    size_t width,
    size_t height,
    int32_t kernel_size,
    double sigma,
    const double* img_in,
    double* img_out
) {
    return felix_hip::gaussianFilterHostImpl<double>(
        width,
        height,
        kernel_size,
        sigma,
        img_in,
        img_out
    );
}

int felix_hip_bspline_prefilter_f32(
    size_t width,
    size_t height,
    const float* img_in,
    float* coeff_padded_out
) {
    return felix_hip::bsplinePrefilterHostImpl<float>(width, height, img_in, coeff_padded_out);
}

int felix_hip_bspline_prefilter_f64(
    size_t width,
    size_t height,
    const double* img_in,
    double* coeff_padded_out
) {
    return felix_hip::bsplinePrefilterHostImpl<double>(width, height, img_in, coeff_padded_out);
}

int felix_hip_multiwindow_f32(
    const float* img_ref,
    const float* img_def,
    const FelixHipRasterConfigF32* cfg,
    const FelixHipMwLevelF32* levels,
    size_t num_levels,
    float* finest_u_out,
    float* finest_v_out
) {
    return felix_hip::multiwindowHostImpl<float>(
        img_ref,
        img_def,
        cfg,
        levels,
        num_levels,
        finest_u_out,
        finest_v_out
    );
}

int felix_hip_multiwindow_f64(
    const double* img_ref,
    const double* img_def,
    const FelixHipRasterConfigF64* cfg,
    const FelixHipMwLevelF64* levels,
    size_t num_levels,
    double* finest_u_out,
    double* finest_v_out
) {
    return felix_hip::multiwindowHostImpl<double>(
        img_ref,
        img_def,
        cfg,
        levels,
        num_levels,
        finest_u_out,
        finest_v_out
    );
}

int felix_hip_raster_f32(
    const float* img_ref,
    const float* img_def,
    const FelixHipRasterConfigF32* cfg,
    const FelixHipMwLevelF32* levels,
    size_t num_levels,
    FelixHipResultsF32* results_out
) {
    return felix_hip::rasterPipelineImpl<float, float>(
        img_ref,
        img_def,
        cfg,
        levels,
        num_levels,
        false,
        nullptr,
        nullptr,
        results_out
    );
}

int felix_hip_raster_f64(
    const double* img_ref,
    const double* img_def,
    const FelixHipRasterConfigF64* cfg,
    const FelixHipMwLevelF64* levels,
    size_t num_levels,
    FelixHipResultsF64* results_out
) {
    return felix_hip::rasterPipelineImpl<double, double>(
        img_ref,
        img_def,
        cfg,
        levels,
        num_levels,
        false,
        nullptr,
        nullptr,
        results_out
    );
}

int felix_hip_raster_mixed(
    const float* img_ref,
    const float* img_def,
    const FelixHipRasterConfigF64* cfg,
    const FelixHipMwLevelF32* levels,
    size_t num_levels,
    FelixHipResultsF64* results_out
) {
    return felix_hip::rasterPipelineImpl<float, double>(
        img_ref,
        img_def,
        cfg,
        levels,
        num_levels,
        false,
        nullptr,
        nullptr,
        results_out
    );
}

int felix_hip_raster_repair_f32(
    const float* img_ref,
    const float* img_def,
    const FelixHipRasterConfigF32* cfg,
    const FelixHipMwLevelF32* levels,
    size_t num_levels,
    const uint8_t* finest_neigh_count,
    const int32_t* finest_neigh,
    FelixHipResultsF32* results_out
) {
    return felix_hip::rasterPipelineImpl<float, float>(
        img_ref,
        img_def,
        cfg,
        levels,
        num_levels,
        true,
        finest_neigh_count,
        finest_neigh,
        results_out
    );
}

int felix_hip_raster_repair_f64(
    const double* img_ref,
    const double* img_def,
    const FelixHipRasterConfigF64* cfg,
    const FelixHipMwLevelF64* levels,
    size_t num_levels,
    const uint8_t* finest_neigh_count,
    const int32_t* finest_neigh,
    FelixHipResultsF64* results_out
) {
    return felix_hip::rasterPipelineImpl<double, double>(
        img_ref,
        img_def,
        cfg,
        levels,
        num_levels,
        true,
        finest_neigh_count,
        finest_neigh,
        results_out
    );
}

int felix_hip_raster_repair_mixed(
    const float* img_ref,
    const float* img_def,
    const FelixHipRasterConfigF64* cfg,
    const FelixHipMwLevelF32* levels,
    size_t num_levels,
    const uint8_t* finest_neigh_count,
    const int32_t* finest_neigh,
    FelixHipResultsF64* results_out
) {
    return felix_hip::rasterPipelineImpl<float, double>(
        img_ref,
        img_def,
        cfg,
        levels,
        num_levels,
        true,
        finest_neigh_count,
        finest_neigh,
        results_out
    );
}

FelixHipWorkspace* felix_hip_workspace_create(void) {
    return new (std::nothrow) FelixHipWorkspace();
}

void felix_hip_workspace_destroy(FelixHipWorkspace* ws) {
    if (ws != nullptr) {
        ws->destroy();
        delete ws;
    }
}

void felix_hip_workspace_invalidate_ref(FelixHipWorkspace* ws) {
    if (ws != nullptr) {
        ws->invalidateRef();
    }
}

}  // extern "C"
