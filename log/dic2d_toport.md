# Felix 2D DIC — Deferred Items to Port

Reference `pyvale` commit: `679ec2db46ba2f65b313ae511eddb00cf9892bca`

## Deferred from First 2D DIC Pass

1. **Gray-Level Residual (GLR) computation and output**
   - Reference: `pyvale/src/pyvale/dic/cpp/dicresidual.{hpp,cpp}`
   - Modes: `DIRECT` (`f - g`) and `CORRECTED` (`a + b*f - g` with local brightness/contrast fields)
   - Affects `ex11_crack_detection.zig` (currently runs 2D displacement correlation only without residual map output).

2. **BMP image loading (`stb_image`)**
   - Reference: `pyvale/src/pyvale/commoncpp/img_read.cpp` (`read_bmp`), `stb_image.h`
   - First pass supports TIFF loading via `libtiff` (8/16/32-bit unsigned integer and 32-bit float) plus in-memory `u8`/`u16`/`u32`/`f32`/`f64` arrays.

3. **HRDIC 10k×10k example (`ex05_hrdic`)**
   - Reference: `pyvale/src/pyvale/examples/dic/ex05_hrdic.py`
   - Requires externally downloaded 10000×10000 TIFF dataset (`HRDIC-example-data`).

4. **Future Scope (beyond core 2D displacement engine)**
   - 2D/3D strain calculation (`pyvale/src/pyvale/strain/`)
   - 3D stereo DIC (`stereomatching.{hpp,cpp}`, `stereoutil.{hpp,cpp}`)
   - Interactive ROI selection tool (handled via `pyvale` ROI tool)
   - Native Zig FFT option to remove C++ PocketFFT dependency (currently vendored via `src/felix/c/pocketfft_hdronly.h` + `pocketfft_wrapper.cpp` for exact parity).
