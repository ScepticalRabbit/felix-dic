<h1 align="center">Felix</h1>

<p align="center"><strong>A high performance native Zig engine for 2D and 3D stereo digital image correlation (DIC) and strain analysis.</strong></p>

<p align="center">
  <a href="https://ziglang.org/download/"><img src="https://img.shields.io/badge/Zig-0.17.1-F7A41D?logo=zig&logoColor=white" alt="Zig version"></a>
  <a href="https://github.com/Computer-Aided-Validation-Laboratory/felix-dic/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/stage-Stage%201%20(Native%20Zig)-informational" alt="Development stage">
</p>

Felix (`felix-dic`) is an experimental native Zig digital image correlation (DIC) engine developed as a translation and greenfield performance optimisation of the [`pyvale`](https://github.com/Computer-Aided-Validation-Laboratory/pyvale) DIC and strain modules. It supports 2D and 3D stereo displacement measurement (`ICGN` and `FALM` optimisers, `SSD`/`NSSD`/`ZNSSD` criteria, `RIGID`/`AFFINE`/`QUAD` shape functions, B-spline and Hermite interpolation, multiwindow and reliability-guided scanning, incremental reference updates, and DLT stereo triangulation) as well as 2D planar and 3D surface strain calculation (`Q4`/`Q9` local polynomial fitting across all five strain formulations).

Felix's Zig core uses stack-resident linear algebra via [`lagomath`](https://github.com/Computer-Aided-Validation-Laboratory/lagomath), vendored PocketFFT for FFT cross-correlation, zero-allocation per-worker scratch buffers, and `std.Io`-backed chunked parallelism (`ParaChunkExecutor`). Felix is currently a pure Zig; C ABI and Python bindings are planned for the future.

## Quick start: Zig

Felix uses [Zig 0.17.1](https://ziglang.org/download/), system `libtiff`, and a local checkout of [`lagomath`](https://github.com/Computer-Aided-Validation-Laboratory/lagomath) at `../lagomath` (configured in [`build.zig.zon`](./build.zig.zon)).

Run the native unit and synthetic test suite from the repository root:

```shell
zig build test-unit
```

To prepare the `pyvale` example and parity test datasets (requires a Python environment with `pyvale` installed, e.g. `.venv`):

```shell
.venv/bin/python scripts/prep_pyvale_examples.py
```

Then build and run an example in optimised mode:

```shell
zig build ex04 -Doptimize=ReleaseFast
```

## User Examples

Run all Zig commands from the repository root after preparing datasets with `scripts/prep_pyvale_examples.py`. Browse the complete examples in [`./src/`](./src/).

### 2D Plate with a hole (`ex02` & `ex03`)

2D DIC on a synthetic plate-with-a-hole sequence in tension (`ex02`) and full 2D DIC followed by `Q4`/`Q9` strain calculation (`ex03`):

```shell
zig build ex02 -Doptimize=ReleaseFast
zig build ex03 -Doptimize=ReleaseFast
```

### 2D DIC Challenge 2.0 (`ex04`)

High-resolution (`4000×501`, `subset_step=1`, 17×17 subsets) 2D DIC Challenge 2.0 benchmark sequence:

```shell
zig build ex04 -Doptimize=ReleaseFast
```

### 2D Incremental DIC & Crack Detection (`ex06` & `ex11`)

Incremental reference updating on large rigid translations (`ex06`) and reliability-guided crack detection displacement mapping (`ex11`):

```shell
zig build ex06 -Doptimize=ReleaseFast
zig build ex11 -Doptimize=ReleaseFast
```

### 3D Stereo Plate with a hole & 3D Strain (`ex09`)

Synchronised 11-frame stereo DIC reconstruction and 3D surface strain (`Q9`, Almansi) on a plate with a hole:

```shell
zig build ex09 -Doptimize=ReleaseFast
```

### 3D Stereo DIC Challenge 1.0 (`ex10`)

Stereo 3D surface reconstruction (`2448×2048`, `subset_size=27`, `subset_step=2`, 4 seeds, full radial/tangential lens distortion):

```shell
zig build ex10 -Doptimize=ReleaseFast
```

## Verification and parity tests

The Zig test suites separate fast synthetic unit tests from lifted `pyvale` parity tests. Run `test-unit` and `test-strain` in Debug or ReleaseSafe, and run the image-based parity suites in `ReleaseSafe`; see `zig build --help` for all targets.

| Command | Purpose |
| --- | --- |
| `zig build test-unit` | Native unit tests and synthetic interpolation, FFT, and optimiser checks. |
| `zig build test-parity -Doptimize=ReleaseSafe` | Lifted `pyvale` 2D DIC parity suite (18 test cases across `ICGN` and `FALM`). |
| `zig build test-strain` | Lifted `pyvale` 2D/3D strain parity suite (30 analytical deformation/formulation cases, partial windows, rank deficiency, and thread equivalence). |
| `zig build test-stereo -Doptimize=ReleaseSafe` | Lifted `pyvale` 3D stereo DIC parity suite (`AFFINE`, incremental, `QUAD`, in-memory `f64` across `ICGN` and `FALM`) plus end-to-end 3D DIC → 3D strain. |

## Benchmarks

Felix includes native Zig benchmark harnesses (`bench-ex04`, `bench-ex02`, `bench-strain`, `bench-stereo`) and Python comparison runners in [`./scripts/`](./scripts/) that compare `ReleaseFast` Felix against `pyvale`'s C++ engine under identical inputs, tolerances, and thread counts:

```shell
zig build -Doptimize=ReleaseFast
.venv/bin/python scripts/compare_pyvale_bench.py --runs 5 --threads 1 4 8
.venv/bin/python scripts/compare_pyvale_strain_bench.py --runs 5 --threads 1 4 8
.venv/bin/python scripts/compare_pyvale_stereo_bench.py --runs 3 --threads 1 4 8
```

Representative `ReleaseFast` speedups over `pyvale` C++ (median wall time, `f64`, `ICGN`):

| Workload | Threads | Felix (ms) | pyvale C++ (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 2D DIC — `ex04` DIC Challenge 2.0 (1 frame, 3,884 subsets) | 8 | 177.8 | 270.4 | **1.52×** |
| 2D DIC — `ex02` Plate with a hole (11 frames, 13,343 subsets) | 8 | 3,278.3 | 4,147.4 | **1.27×** |
| 2D Strain — `Q4 ALMANSI` (150×150×10 frames) | 4 | 43.0 | 86.1 | **2.00×** |
| 2D Strain — `Q9 HENCKY` (150×150×10 frames) | 8 | 63.5 | 95.1 | **1.50×** |
| 3D Stereo DIC — `ex09` Plate with a hole (11 stereo pairs) | 8 | 5,924.1 | 7,727.5 | **1.30×** |

See [`log/why_zig_is_faster.md`](./log/why_zig_is_faster.md) for a breakdown of the performance differences and suggested C++ optimisations, and [`log/dic2d_toport.md`](./log/dic2d_toport.md) for deferred features (such as GLR/BMP image loading and HRDIC).

## Zig API

The public Zig API entry point is [`src/felix/zig/felix.zig`](./src/felix/zig/felix.zig). Within this repository, examples and tests import it as the `felix` module:

```zig
const felix = @import("felix");
```

Key entry points and types exposed by `felix`:

- **2D DIC**: `felix.calculate2dFiles(...)` and `felix.calculate2dImages(...)` with `felix.Config`, `felix.RoiMask`, `felix.SeedPoint`, and `felix.DicResults`.
- **3D Stereo DIC**: `felix.calculate3dFiles(...)` and `felix.calculate3dImages(...)` with `felix.loadCalibFile(...)` and `felix.Calib`.
- **2D & 3D Strain**: `felix.calculateStrain(...)`, `felix.calculateStrain2dFromDic(...)`, and `felix.calculateStrain3dFromDic(...)` with `felix.StrainConfig`, `felix.PolyOrder`, `felix.StrainForm`, and `felix.StrainResults`.
- **Image I/O & Filtering**: `felix.readTiff(...)` and `felix.applyGaussianFilter(...)`.

The orchestration entry functions live in [`src/felix/zig/engine.zig`](./src/felix/zig/engine.zig) (2D & 3D DIC) and [`src/felix/zig/strain.zig`](./src/felix/zig/strain.zig) (2D & 3D strain).

## Project Layout

Useful locations:

- `src/`: Zig examples (`ex*.zig`), parity/unit tests (`test_*.zig`), benchmarks (`bench_*.zig`), and core Felix source
- `src/felix/zig/`: core Zig DIC, stereo, and strain engine modules
- `src/felix/zig/felix.zig`: public Zig API entry point
- `src/felix/c/`: vendored PocketFFT header and thin `extern "C"` wrapper
- `scripts/`: dataset preparation (`prep_pyvale_examples.py`) and benchmark comparison runners
- `data/`: locally generated example and parity test datasets (git-ignored)
- `log/`: engineering notes, performance analysis (`why_zig_is_faster.md`), and deferred feature tracking
- `out/`: Zig example and benchmark output

## Provenance and Attribution

Felix is an experimental research port inspired by and verified against the [`pyvale`](https://github.com/Computer-Aided-Validation-Laboratory/pyvale) DIC engine developed by the Computer Aided Validation Laboratory. It uses [`lagomath`](https://github.com/Computer-Aided-Validation-Laboratory/lagomath) for linear algebra and bundles [PocketFFT](https://gitlab.mpcdf.mpg.de/mtr/pocketfft) for FFT cross-correlation.
