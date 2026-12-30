# Felix DIC — Laptop CPU vs. iGPU (HIP) Performance & Architecture Summary

## 1. Test Hardware & Environment

- **CPU:** AMD Ryzen 7 8845HS (8 physical cores / 16 threads, Zen 4 with AVX-512)
- **iGPU:** AMD Radeon 780M (`gfx1103`, RDNA3 APU)
  - **Compute Units (CUs):** 12
  - **SIMDs per CU:** 2 (24 simultaneous Wave32 SIMD execution units)
  - **Wavefront size:** 32 (Wave32)
  - **Max resident Wave32 warps:** 32 per CU → **384 warps in flight** (12,288 concurrent threads)
  - **Max clock:** 2.70 GHz
  - **Cache / Memory:** 32 KB L1, 2 MB L2, shared system DDR5/LPDDR5 (~80–100 GB/s)
- **Software:** Ubuntu 24.04.5 LTS, ROCm 7.2.4 (`hipcc` 7.2.53211, `hipFFT`), Zig 0.17.1
- **Build:** `ReleaseFast`, `-Dgpu=true`, `-Dprecision=f64` and `-Dprecision=f32`

## 2. Benchmark Workload (`ex04_dic_challenge`)

- **Images:** `4000 × 501` TIFFs (2,004,000 pixels per frame)
- **ROI:** Narrow strip of 66,300 pixels → **3,884 subsets**
- **Parameters:** `subset_size = 17`, `subset_step = 1`, `max_disp = 10`, `.znssd`, `.affine` (6 params), `.icgn`, `.bspline`, `.fft_multi_win`, 5×5 Gaussian prefilter (`sigma = 1.0`)
- **Measurement:** End-to-end `correlate2dFiles` (TIFF read + host Gaussian filter + pyramid setup + B-spline prefilter + multiwindow FFT + IC-GN + result assembly), 1 warmup + 5 measured runs.

## 3. Measured Results (`ReleaseFast`)

### `f64` (`-Dprecision=f64`, `--fft-precision f64`)

| Strategy | Threads | Median (ms) | Min / Max (ms) | Throughput (subsets/s) |
| --- | --- | ---: | ---: | ---: |
| CPU `.raster` | 1 | 315.3 | 310.3 / 315.7 | 12,320 |
| CPU `.raster` | 8 | 66.0 | 65.7 / 69.4 | 58,806 |
| CPU `.raster` | 16 (`0`) | 63.3 | 60.3 / 64.6 | 61,325 |
| CPU `.raster_simd` | 1 | 173.3 | 169.5 / 173.6 | 22,418 |
| CPU `.raster_simd` | 8 | 52.6 | 47.0 / 54.6 | 73,875 |
| CPU `.raster_simd` | 16 (`0`) | 47.0 | 44.1 / 52.7 | 82,620 |
| CPU `.raster_repair` | 1 | 174.6 | 171.1 / 175.3 | 22,251 |
| CPU `.raster_repair` | 8 | **50.9** | 48.4 / 56.3 | **76,270** |
| CPU `.raster_repair` | 16 (`0`) | **46.5** | 44.4 / 51.8 | **83,543** |
| GPU `.raster_gpu` | GPU (host: 8) | 192.3 | 189.7 / 215.9 | 20,197 |
| GPU `.raster_repair_gpu` | GPU (host: 8) | 195.9 | 192.0 / 223.3 | 19,830 |

### `f32` (`-Dprecision=f32`, `--fft-precision f32`)

| Strategy | Threads | Median (ms) | Min / Max (ms) | Throughput (subsets/s) |
| --- | --- | ---: | ---: | ---: |
| CPU `.raster` | 1 | 326.9 | 324.0 / 329.2 | 11,881 |
| CPU `.raster` | 8 | **68.4** | 65.2 / 77.8 | **56,780** |
| CPU `.raster` | 16 (`0`) | **63.1** | 60.4 / 66.2 | **61,547** |
| CPU `.raster_simd` | 1 | 221.4 | 220.9 / 224.9 | 17,546 |
| CPU `.raster_simd` | 8 | 75.9 | 74.5 / 78.3 | 51,192 |
| CPU `.raster_simd` | 16 (`0`) | 67.0 | 62.3 / 70.2 | 57,947 |
| CPU `.raster_repair` | 1 | 228.1 | 215.9 / 233.3 | 17,027 |
| CPU `.raster_repair` | 8 | 80.8 | 75.2 / 85.8 | 48,056 |
| CPU `.raster_repair` | 16 (`0`) | 67.5 | 66.2 / 77.8 | 57,507 |
| GPU `.raster_gpu` | GPU (host: 8) | 112.6 | 109.3 / 113.8 | 34,507 |
| GPU `.raster_repair_gpu` | GPU (host: 8) | 108.8 | 106.8 / 111.3 | 35,686 |

### Numerical Parity (CPU vs. GPU on `ex04_dic_challenge`)

- **`f64` `.raster_gpu`:** 3884 / 3884 valid, mean `|du| = 4.54e-5 px`, mean `|dv| = 4.61e-5 px`
- **`f32` `.raster_gpu`:** 3884 / 3884 valid, mean `|du| = 3.24e-5 px`, mean `|dv| = 3.37e-5 px`
- **`f64` `.raster_repair_gpu`:** 3884 / 3884 valid, mean `|du| = 7.21e-5 px`, mean `|dv| = 7.88e-5 px`
- **`f32` `.raster_repair_gpu`:** 3884 / 3884 valid (CPU `f32` SIMD: 3879), mean `|du| = 1.09e-4 px`, mean `|dv| = 7.05e-5 px`

## 4. Why the iGPU Is Currently Slower Than the 8-Core CPU on `ex04`

1. **Very small subset count (3,884 subsets):** The `ex04` ROI is a thin strip, so an 8-core Zen 4 CPU finishes the whole frame in ~50 ms. Fixed GPU setup costs dominate.
2. **Uncached `hipfftPlanMany` + `hipMalloc`/`hipFree` per call:** The current v1 HIP pipeline creates and destroys `hipfftHandle` plans and all VRAM buffers on every call. `rocFFT`/`hipFFT` plan creation alone can cost tens of milliseconds per call.
3. **Host-side prep & upload:** TIFF decoding, 5×5 Gaussian filtering, and `f64 → F` conversion still run on the host before uploading two 2M-pixel images.
4. **RDNA3 FP64 rate-limiting:** Consumer RDNA3 executes `f64` at a small fraction of `f32` throughput (`f32` GPU is **1.77× faster** than `f64` GPU: 109 ms vs. 192 ms).
5. **iGPU hardware limits:** Only 12 CUs and shared DDR5 memory bandwidth (~80–100 GB/s).

## 5. Hardware Comparison: Radeon 780M iGPU vs. Desktop RX 9070 XT

| Spec | Radeon 780M iGPU (`gfx1103`, RDNA3) | Radeon RX 9070 XT (`gfx1201`, RDNA4) | Ratio |
| --- | ---: | ---: | ---: |
| Compute Units (CUs) | 12 | 64 | **5.33×** |
| Simultaneous Wave32 SIMD units | 24 | 128 | **5.33×** |
| Max resident Wave32 warps | 384 (12,288 threads) | 2,048 (65,536 threads) | **5.33×** |
| Max Boost Clock | 2.70 GHz | ~2.97 GHz | **1.10×** |
| Memory Bandwidth | ~80–100 GB/s (shared DDR5) | ~640 GB/s (256-bit GDDR6) | **~6.5–8×** |
| Large Cache | 2 MB L2 | 64 MB Infinity Cache + L2 | **32×+** |

## 6. Ideas to Make the Comparison More Interesting

- **Scale up subset count:** Benchmark a full-frame dense ROI (e.g. 50,000 to 500,000+ subsets) or larger subset sizes (`21×21`, `31×31`) where GPU occupancy saturates all CUs.
- **Multi-frame sequence (e.g. 20–100 frames):** Amortise `hipfftHandle` plan creation, reference B-spline prefilter, and VRAM buffer allocations across frames (matching real DIC experiments).
- **Separate timing breakdown:** Report host I/O + Gaussian filter vs. GPU upload + B-spline vs. `hipFFT` plan creation vs. `hipFFT` execution vs. IC-GN kernel time.
- **On-device Gaussian pre-filtering:** Upload raw `u8`/`u16` images once and run separable Gaussian blur + B-spline prefilter on-device.
- **Mixed precision (`f32` image/interpolation + `f64` Hessian/accumulation):** Capture `f32` bandwidth/throughput on RDNA3/RDNA4 while preserving `f64` numerical stability.
