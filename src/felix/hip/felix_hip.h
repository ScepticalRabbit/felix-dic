#ifndef FELIX_HIP_H
#define FELIX_HIP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum FelixHipStatus {
    FELIX_HIP_OK = 0,
    FELIX_HIP_ERR_RUNTIME = 1,
    FELIX_HIP_ERR_FFT = 2,
    FELIX_HIP_ERR_INVALID_ARG = 3,
    FELIX_HIP_ERR_UNSUPPORTED = 4,
} FelixHipStatus;

typedef struct FelixHipMwLevelF32 {
    size_t num_ss;
    int32_t grid_nx;
    int32_t grid_ny;
    int32_t step;
    int32_t ss_size;
    int32_t search_area;
    const float* coords;
    const uint8_t* active_ss;
    const int32_t* mask;
    const uint8_t* seed_count;
    const int32_t* seed_idx;
} FelixHipMwLevelF32;

typedef struct FelixHipMwLevelF64 {
    size_t num_ss;
    int32_t grid_nx;
    int32_t grid_ny;
    int32_t step;
    int32_t ss_size;
    int32_t search_area;
    const double* coords;
    const uint8_t* active_ss;
    const int32_t* mask;
    const uint8_t* seed_count;
    const int32_t* seed_idx;
} FelixHipMwLevelF64;

typedef struct FelixHipRasterConfigF32 {
    int32_t px_hori;
    int32_t px_vert;
    int32_t ss_size;
    int32_t max_iter;
    int32_t out_of_frame_policy;
    int32_t fft_filter;
    int32_t fft_filter_radius;
    int32_t gpu_chunk_size;
    int32_t fft_use_f32;
    int32_t temporal_seeding;
    int32_t image_filter_kernel;
    int32_t interp_routine;
    int32_t corr_crit;
    int32_t shape_func;
    int32_t optimizer;
    float precision;
    float threshold;
    float fft_filter_threshold;
    float fft_filter_corr_power;
    float image_filter_sigma;
} FelixHipRasterConfigF32;

typedef struct FelixHipRasterConfigF64 {
    int32_t px_hori;
    int32_t px_vert;
    int32_t ss_size;
    int32_t max_iter;
    int32_t out_of_frame_policy;
    int32_t fft_filter;
    int32_t fft_filter_radius;
    int32_t gpu_chunk_size;
    int32_t fft_use_f32;
    int32_t temporal_seeding;
    int32_t image_filter_kernel;
    int32_t interp_routine;
    int32_t corr_crit;
    int32_t shape_func;
    int32_t optimizer;
    double precision;
    double threshold;
    double fft_filter_threshold;
    double fft_filter_corr_power;
    double image_filter_sigma;
} FelixHipRasterConfigF64;

typedef struct FelixHipWorkspace FelixHipWorkspace;

FelixHipWorkspace* felix_hip_workspace_create(void);
void felix_hip_workspace_destroy(FelixHipWorkspace* ws);
void felix_hip_workspace_invalidate_ref(FelixHipWorkspace* ws);

typedef struct FelixHipTimings {
    double h2d_ms;
    double bspline_ms;
    double fft_plan_ms;
    double fft_exec_ms;
    double icgn_ms;
    double repair_ms;
    double d2h_ms;
    double total_ms;
} FelixHipTimings;

typedef struct FelixHipResultsF32 {
    float* u;
    float* v;
    float* cost;
    float* ftol;
    float* xtol;
    int32_t* iter;
    uint8_t* converged;
    uint8_t* valid_match;
    float* p;
    FelixHipTimings* timings;
    FelixHipWorkspace* workspace;
} FelixHipResultsF32;

typedef struct FelixHipResultsF64 {
    double* u;
    double* v;
    double* cost;
    double* ftol;
    double* xtol;
    int32_t* iter;
    uint8_t* converged;
    uint8_t* valid_match;
    double* p;
    FelixHipTimings* timings;
    FelixHipWorkspace* workspace;
} FelixHipResultsF64;

/* Smoke tests verifying HIP runtime + hipFFT linkage for both precisions. */
int felix_hip_smoke_add_f32(
    const float* lhs,
    const float* rhs,
    float* out,
    size_t count
);

int felix_hip_smoke_add_f64(
    const double* lhs,
    const double* rhs,
    double* out,
    size_t count
);

int felix_hip_smoke_fft_f32(
    size_t rows,
    size_t cols,
    const float* input,
    float* roundtrip_out
);

int felix_hip_smoke_fft_f64(
    size_t rows,
    size_t cols,
    const double* input,
    double* roundtrip_out
);

/* Standalone GPU Gaussian pre-filter helper for parity tests. */
int felix_hip_gaussian_filter_f32(
    size_t width,
    size_t height,
    int32_t kernel_size,
    double sigma,
    const float* img_in,
    float* img_out
);

int felix_hip_gaussian_filter_f64(
    size_t width,
    size_t height,
    int32_t kernel_size,
    double sigma,
    const double* img_in,
    double* img_out
);

/* Standalone GPU B-spline prefilter helper for intermediate parity tests. */
int felix_hip_bspline_prefilter_f32(
    size_t width,
    size_t height,
    const float* img_in,
    float* coeff_padded_out
);

int felix_hip_bspline_prefilter_f64(
    size_t width,
    size_t height,
    const double* img_in,
    double* coeff_padded_out
);

/* Standalone GPU multiwindow FFT initial guess helper for parity tests. */
int felix_hip_multiwindow_f32(
    const float* img_ref,
    const float* img_def,
    const FelixHipRasterConfigF32* cfg,
    const FelixHipMwLevelF32* levels,
    size_t num_levels,
    float* finest_u_out,
    float* finest_v_out
);

int felix_hip_multiwindow_f64(
    const double* img_ref,
    const double* img_def,
    const FelixHipRasterConfigF64* cfg,
    const FelixHipMwLevelF64* levels,
    size_t num_levels,
    double* finest_u_out,
    double* finest_v_out
);

/* Full single-shot VRAM pipeline: B-spline + Multiwindow hipFFT + IC-GN Raster. */
int felix_hip_raster_f32(
    const float* img_ref,
    const float* img_def,
    const FelixHipRasterConfigF32* cfg,
    const FelixHipMwLevelF32* levels,
    size_t num_levels,
    FelixHipResultsF32* results_out
);

int felix_hip_raster_f64(
    const double* img_ref,
    const double* img_def,
    const FelixHipRasterConfigF64* cfg,
    const FelixHipMwLevelF64* levels,
    size_t num_levels,
    FelixHipResultsF64* results_out
);

int felix_hip_raster_mixed(
    const float* img_ref,
    const float* img_def,
    const FelixHipRasterConfigF64* cfg,
    const FelixHipMwLevelF32* levels,
    size_t num_levels,
    FelixHipResultsF64* results_out
);

/* Full single-shot VRAM pipeline: B-spline + Multiwindow hipFFT + Raster + Sparse Repair. */
int felix_hip_raster_repair_f32(
    const float* img_ref,
    const float* img_def,
    const FelixHipRasterConfigF32* cfg,
    const FelixHipMwLevelF32* levels,
    size_t num_levels,
    const uint8_t* finest_neigh_count,
    const int32_t* finest_neigh,
    FelixHipResultsF32* results_out
);

int felix_hip_raster_repair_f64(
    const double* img_ref,
    const double* img_def,
    const FelixHipRasterConfigF64* cfg,
    const FelixHipMwLevelF64* levels,
    size_t num_levels,
    const uint8_t* finest_neigh_count,
    const int32_t* finest_neigh,
    FelixHipResultsF64* results_out
);

int felix_hip_raster_repair_mixed(
    const float* img_ref,
    const float* img_def,
    const FelixHipRasterConfigF64* cfg,
    const FelixHipMwLevelF32* levels,
    size_t num_levels,
    const uint8_t* finest_neigh_count,
    const int32_t* finest_neigh,
    FelixHipResultsF64* results_out
);

#ifdef __cplusplus
}
#endif

#endif /* FELIX_HIP_H */
