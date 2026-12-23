#ifndef FELIX_POCKETFFT_WRAPPER_H
#define FELIX_POCKETFFT_WRAPPER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double re;
    double im;
} felix_complex_f64;

typedef struct {
    float re;
    float im;
} felix_complex_f32;

int felix_r2c_2d_f64(
    size_t rows,
    size_t cols,
    const double *data_in,
    felix_complex_f64 *data_out
);

int felix_c2r_2d_f64(
    size_t rows,
    size_t cols,
    const felix_complex_f64 *data_in,
    double *data_out
);

int felix_r2c_2d_f32(
    size_t rows,
    size_t cols,
    const float *data_in,
    felix_complex_f32 *data_out
);

int felix_c2r_2d_f32(
    size_t rows,
    size_t cols,
    const felix_complex_f32 *data_in,
    float *data_out
);

#ifdef __cplusplus
}
#endif

#endif
