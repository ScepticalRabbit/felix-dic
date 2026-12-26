// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const buildoptions = @import("buildoptions.zig");
const build_options = @import("build_options").values;

pub const SimdMode = buildoptions.SimdMode;
pub const BsplineSimdMode = buildoptions.BsplineSimdMode;
pub const Precision = buildoptions.Precision;

pub const default_precision = switch (build_options.precision) {
    .f32 => f32,
    .f64 => f64,
};

pub const F = default_precision;
pub const Scal = F;
pub const Scalar = F;

pub const default_simd: SimdMode = @field(SimdMode, @tagName(build_options.simd));
pub const bspline_simd_mode: BsplineSimdMode =
    @field(BsplineSimdMode, @tagName(build_options.bspline_simd));

fn defaultSimdVecWidthForPrecision(comptime T: type) comptime_int {
    if (build_options.simd_vector_width > 0) {
        return @intCast(build_options.simd_vector_width);
    }
    return switch (T) {
        f32 => 16,
        f64 => 8,
        else => @compileError("Unsupported Felix floating-point type."),
    };
}

pub const SimdWidth: comptime_int = defaultSimdVecWidthForPrecision(F);
pub const S: comptime_int = SimdWidth;
pub const RgSimdWidth: comptime_int = @intCast(build_options.rg_simd_width);
pub const gpu_enabled: bool = build_options.gpu;

pub const VecSF = @Vector(S, F);
pub const VecSU = @Vector(S, usize);
pub const VecSI = @Vector(S, isize);
pub const VecSI32 = @Vector(S, i32);
pub const VecSB = @Vector(S, bool);
pub const VecSU8 = @Vector(S, u8);
