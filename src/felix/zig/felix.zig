// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const calib = @import("calib.zig");
const config = @import("config.zig");
const correlate = @import("correlate.zig");
const image = @import("image.zig");
const results = @import("results.zig");
const roi = @import("roi.zig");
const strain = @import("strain.zig");

pub const correlate2dImages = correlate.correlate2dImages;
pub const correlate2dFiles = correlate.correlate2dFiles;
pub const correlate3dImages = correlate.correlate3dImages;
pub const correlate3dFiles = correlate.correlate3dFiles;

pub const calculateStrain = strain.calculateStrain;
pub const calculateStrain2dFromDic = strain.calculateStrain2dFromDic;
pub const calculateStrain3dFromDic = strain.calculateStrain3dFromDic;

pub const Config = config.Config;
pub const CorrCrit = config.CorrCrit;
pub const CorrStrategy = config.CorrStrategy;
pub const PrecisionMode = config.PrecisionMode;
pub const IncrementalCond = config.IncrementalCond;
pub const InterpRoutine = config.InterpRoutine;
pub const MultiwindowParams = config.MultiwindowParams;
pub const OptimizerKind = config.OptimizerKind;
pub const OutOfFramePolicy = config.OutOfFramePolicy;
pub const PrintLevel = config.PrintLevel;
pub const SaveConfig = config.SaveConfig;
pub const SeedPoint = config.SeedPoint;
pub const SeedStrategy = config.SeedStrategy;
pub const StereoSeedStrategy = config.StereoSeedStrategy;
pub const ShapeFunc = config.ShapeFunc;

pub const Image = image.Image;
pub const PixelData = image.PixelData;
pub const RoiMask = roi.RoiMask;
pub const CamIntrinsics = calib.CamIntrinsics;
pub const Calib = calib.Calib;
pub const DicResults = results.DicResults;
pub const PolyOrder = strain.PolyOrder;
pub const StrainForm = strain.StrainForm;
pub const StrainConfig = strain.StrainConfig;
pub const StrainSaveConfig = strain.StrainSaveConfig;
pub const StrainInput = strain.StrainInput;
pub const StrainResults = strain.StrainResults;

pub const loadCalibFile = calib.loadCalibFile;
pub const readTiff = image.readTiff;
pub const getPixelF64 = image.getPixelF64;

pub const initRectRoiMask = roi.initRectRoiMask;
pub const loadRawRoiMask = roi.loadRawRoiMask;
pub const deinitRoiMask = roi.deinitRoiMask;
pub const deinitImage = image.deinitImage;
pub const deinitDicResults = results.deinitDicResults;
pub const deinitStrainResults = strain.deinitStrainResults;

test {
    _ = @import("test_unit.zig");
}
