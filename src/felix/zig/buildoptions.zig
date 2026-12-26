// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

pub const Precision = enum {
    f32,
    f64,

    pub fn defaultSimdVectorWidth(precision: Precision) u32 {
        return switch (precision) {
            .f32 => 16,
            .f64 => 8,
        };
    }
};

pub const SimdMode = enum { off, on };
pub const BsplineSimdMode = enum { outer, inner };

pub const Options = struct {
    precision: Precision = .f64,
    simd: SimdMode = .on,
    simd_vector_width: u32 = 0,
    bspline_simd: BsplineSimdMode = .outer,
    rg_simd_width: u32 = 4,
    gpu: bool = false,
};
