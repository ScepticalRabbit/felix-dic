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

pub const default_simd: SimdMode = @field(SimdMode, @tagName(build_options.simd));
pub const bspline_simd_mode: BsplineSimdMode =
    @field(BsplineSimdMode, @tagName(build_options.bspline_simd));

pub fn simdWidthFor(comptime T: type) comptime_int {
    if (build_options.simd_vector_width > 0) {
        return @intCast(build_options.simd_vector_width);
    }
    return switch (T) {
        f32 => 16,
        f64 => 8,
        else => @compileError("Unsupported Felix floating-point type."),
    };
}

pub const SimdWidthF32: comptime_int = simdWidthFor(f32);
pub const SimdWidthF64: comptime_int = simdWidthFor(f64);
pub const RgSimdWidth: comptime_int = @intCast(build_options.rg_simd_width);
pub const gpu_enabled: bool = build_options.gpu;

pub const VecF32 = @Vector(SimdWidthF32, f32);
pub const VecF64 = @Vector(SimdWidthF64, f64);

pub fn VecF(comptime T: type) type {
    return @Vector(simdWidthFor(T), T);
}

pub fn VecU(comptime T: type) type {
    return @Vector(simdWidthFor(T), usize);
}

pub fn VecB(comptime T: type) type {
    return @Vector(simdWidthFor(T), bool);
}
