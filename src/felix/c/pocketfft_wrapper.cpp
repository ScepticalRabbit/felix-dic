#include "pocketfft_wrapper.h"
#include "pocketfft_hdronly.h"

#include <complex>
#include <cstddef>

namespace {

template <typename Real, typename CComplex>
int run_r2c_2d(
    size_t rows,
    size_t cols,
    const Real *data_in,
    CComplex *data_out
) {
    if (rows == 0 || cols == 0 || data_in == nullptr || data_out == nullptr) {
        return -1;
    }
    try {
        const size_t n_complex = cols / 2 + 1;
        const pocketfft::shape_t shape_in = {rows, cols};
        const pocketfft::shape_t axes = {0, 1};
        const pocketfft::stride_t stride_in = {
            static_cast<std::ptrdiff_t>(cols * sizeof(Real)),
            static_cast<std::ptrdiff_t>(sizeof(Real)),
        };
        const pocketfft::stride_t stride_out = {
            static_cast<std::ptrdiff_t>(
                n_complex * sizeof(std::complex<Real>)
            ),
            static_cast<std::ptrdiff_t>(sizeof(std::complex<Real>)),
        };
        auto *out_ptr = reinterpret_cast<std::complex<Real> *>(data_out);
        pocketfft::r2c(
            shape_in,
            stride_in,
            stride_out,
            axes,
            pocketfft::FORWARD,
            data_in,
            out_ptr,
            static_cast<Real>(1),
            1
        );
        return 0;
    } catch (...) {
        return -2;
    }
}

template <typename Real, typename CComplex>
int run_c2r_2d(
    size_t rows,
    size_t cols,
    const CComplex *data_in,
    Real *data_out
) {
    if (rows == 0 || cols == 0 || data_in == nullptr || data_out == nullptr) {
        return -1;
    }
    try {
        const size_t n_complex = cols / 2 + 1;
        const pocketfft::shape_t shape_out = {rows, cols};
        const pocketfft::shape_t axes = {0, 1};
        const pocketfft::stride_t stride_in = {
            static_cast<std::ptrdiff_t>(
                n_complex * sizeof(std::complex<Real>)
            ),
            static_cast<std::ptrdiff_t>(sizeof(std::complex<Real>)),
        };
        const pocketfft::stride_t stride_out = {
            static_cast<std::ptrdiff_t>(cols * sizeof(Real)),
            static_cast<std::ptrdiff_t>(sizeof(Real)),
        };
        const auto *in_ptr =
            reinterpret_cast<const std::complex<Real> *>(data_in);
        pocketfft::c2r(
            shape_out,
            stride_in,
            stride_out,
            axes,
            pocketfft::BACKWARD,
            in_ptr,
            data_out,
            static_cast<Real>(1),
            1
        );
        return 0;
    } catch (...) {
        return -2;
    }
}

} // namespace

extern "C" {

int felix_r2c_2d_f64(
    size_t rows,
    size_t cols,
    const double *data_in,
    felix_complex_f64 *data_out
) {
    return run_r2c_2d<double, felix_complex_f64>(
        rows, cols, data_in, data_out
    );
}

int felix_c2r_2d_f64(
    size_t rows,
    size_t cols,
    const felix_complex_f64 *data_in,
    double *data_out
) {
    return run_c2r_2d<double, felix_complex_f64>(
        rows, cols, data_in, data_out
    );
}

int felix_r2c_2d_f32(
    size_t rows,
    size_t cols,
    const float *data_in,
    felix_complex_f32 *data_out
) {
    return run_r2c_2d<float, felix_complex_f32>(
        rows, cols, data_in, data_out
    );
}

int felix_c2r_2d_f32(
    size_t rows,
    size_t cols,
    const felix_complex_f32 *data_in,
    float *data_out
) {
    return run_c2r_2d<float, felix_complex_f32>(
        rows, cols, data_in, data_out
    );
}

} // extern "C"
