// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

pub const config = @import("config.zig");
pub const engine = @import("engine.zig");
pub const fourier = @import("fourier.zig");
pub const image = @import("image.zig");
pub const interp = @import("interp.zig");
pub const multiwindow = @import("multiwindow.zig");
pub const optimizer = @import("optimizer.zig");
pub const parachunkexec = @import("parachunkexec.zig");
pub const results = @import("results.zig");
pub const rg = @import("rg.zig");
pub const roi = @import("roi.zig");
pub const roi_update = @import("roi_update.zig");
pub const scalingpolicy = @import("scalingpolicy.zig");
pub const scans = @import("scans.zig");
pub const shapefunc = @import("shapefunc.zig");
pub const subset = @import("subset.zig");

pub const Config = config.Config;
pub const CorrCrit = config.CorrCrit;
pub const FftPrecision = config.FftPrecision;
pub const IncrementalCond = config.IncrementalCond;
pub const InterpRoutine = config.InterpRoutine;
pub const MultiwindowParams = config.MultiwindowParams;
pub const OptimizerKind = config.OptimizerKind;
pub const SaveConfig = config.SaveConfig;
pub const ScanMethod = config.ScanMethod;
pub const SeedPoint = config.SeedPoint;
pub const ShapeFunc = config.ShapeFunc;

pub const Image = image.Image;
pub const PixelData = image.PixelData;
pub const RoiMask = roi.RoiMask;
pub const DicResults = results.DicResults;

pub const readTiff = image.readTiff;
pub const applyGaussianFilter = image.applyGaussianFilter;
pub const calculate2dImages = engine.calculate2dImages;
pub const calculate2dFiles = engine.calculate2dFiles;
pub const shouldUpdateRef = engine.shouldUpdateRef;
