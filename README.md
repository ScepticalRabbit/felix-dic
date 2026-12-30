<h1 align="center">Felix</h1>

<p align="center"><strong>A high performance native Zig engine for 2D and 3D stereo digital image correlation (DIC) and strain analysis.</strong></p>

<p align="center">
  <a href="https://ziglang.org/download/"><img src="https://img.shields.io/badge/Zig-0.17.1-F7A41D?logo=zig&logoColor=white" alt="Zig version"></a>
  <a href="https://github.com/ScepticalRabbit/felix-dic/actions/workflows/zig-tests.yaml"><img src="https://img.shields.io/github/actions/workflow/status/ScepticalRabbit/felix-dic/zig-tests.yaml?branch=main&label=zig-tests" alt="Zig Tests"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white" alt="Supported Python versions"></a>
  <a href="https://github.com/ScepticalRabbit/felix-dic/actions/workflows/python-package.yaml"><img src="https://img.shields.io/github/actions/workflow/status/ScepticalRabbit/felix-dic/python-package.yaml?branch=main&label=python-tests" alt="Python Tests"></a>
  <a href="https://github.com/ScepticalRabbit/felix-dic/blob/main/LICENSE"><img src="https://img.shields.io/github/license/ScepticalRabbit/felix-dic" alt="MIT license"></a>
</p>

Felix (`felix-dic`) is an experimental native Zig digital image correlation (DIC) engine developed as a translation and greenfield performance optimisation of the [`pyvale`](https://github.com/Computer-Aided-Validation-Laboratory/pyvale) DIC and strain modules. It supports 2D and 3D stereo displacement measurement (`ICGN` and `FALM` optimisers, `SSD`/`NSSD`/`ZNSSD` criteria, `RIGID`/`AFFINE`/`QUAD` shape functions, B-spline and Hermite interpolation, multiwindow and reliability-guided scanning, incremental reference updates, and DLT stereo triangulation) as well as 2D planar and 3D surface strain calculation (`Q4`/`Q9` local polynomial fitting across all five strain formulations).

Felix's Zig core uses stack-resident linear algebra via [`lagomath`](https://github.com/Computer-Aided-Validation-Laboratory/lagomath), vendored PocketFFT for FFT cross-correlation, zero-allocation per-worker scratch buffers, and `std.Io`-backed chunked parallelism (`ParaChunkExecutor`). The Python bindings use Lagobind and Cython to call the Zig engine from NumPy workflows.

## Quick start: Zig

Felix uses [Zig 0.17.1](https://ziglang.org/download/), system `libtiff`, and a local checkout of [`lagomath`](https://github.com/Computer-Aided-Validation-Laboratory/lagomath) at `../lagomath` (configured in [`build.zig.zon`](./build.zig.zon)).

Run the native unit and synthetic test suite from the repository root:

```shell
zig build test-unit
```

Prepare the demo datasets in a Python environment with `pyvale` installed:

```shell
.venv/bin/python scripts/prep_pyvale_examples.py --demos-only
```

Then build and run an example in optimised mode:

```shell
zig build ex04 -Doptimize=ReleaseFast
```

## Quick start: Python

Create a Python 3.11 or newer virtual environment. Install Felix from the repository root with the same system `libtiff` and sibling Lagomath checkout used for Zig.

```shell
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python scripts/prep_pyvale_examples.py --demos-only
.venv/bin/python -m felix.pydemos.ex04_dic_challenge
```

Use `import felix` for the public Python API. Call `felix.correlate2d(...)` or `felix.correlate3d(...)` with NumPy image stacks, or use `felix.correlate2d_files(...)` and `felix.correlate3d_files(...)` for TIFF sequences. Pass correlation results to `felix.calculate_strain(...)`.

## User Demos

Run the demos from the repository root after preparing the datasets. Both versions write to `out/`, with the Python directories prefixed by `py_`. For example, `ex04` writes to `out/ex04_dic_challenge/` in Zig and `out/py_ex04_dic_challenge/` in Python.

Browse the [Zig demos](./src/) or [Python demos](./src/felix/pydemos/).

### 2D Plate with a hole (`ex02` & `ex03`)

2D DIC on a synthetic plate-with-a-hole sequence in tension (`ex02`) and full 2D DIC followed by `Q4`/`Q9` strain calculation (`ex03`):

```shell
zig build ex02 -Doptimize=ReleaseFast
.venv/bin/python -m felix.pydemos.ex02_plate_with_hole
zig build ex03 -Doptimize=ReleaseFast
.venv/bin/python -m felix.pydemos.ex03_plate_with_hole_strain
```

### 2D DIC Challenge 2.0 (`ex04`)

High-resolution (`4000×501`, `subset_step=1`, 17×17 subsets) 2D DIC Challenge 2.0 benchmark sequence:

```shell
zig build ex04 -Doptimize=ReleaseFast
.venv/bin/python -m felix.pydemos.ex04_dic_challenge
```

### 2D Incremental DIC & Crack Detection (`ex06` & `ex11`)

Incremental reference updating on large rigid translations (`ex06`) and reliability-guided crack detection displacement mapping (`ex11`):

```shell
zig build ex06 -Doptimize=ReleaseFast
.venv/bin/python -m felix.pydemos.ex06_incremental
zig build ex11 -Doptimize=ReleaseFast
.venv/bin/python -m felix.pydemos.ex11_crack_detection
```

### 3D Stereo Plate with a hole & 3D Strain (`ex09`)

Synchronised 11-frame stereo DIC reconstruction and 3D surface strain (`Q9`, Almansi) on a plate with a hole:

```shell
zig build ex09 -Doptimize=ReleaseFast
.venv/bin/python -m felix.pydemos.ex09_stereo_platehole
```

### 3D Stereo DIC Challenge 1.0 (`ex10`)

Stereo 3D surface reconstruction (`2448×2048`, `subset_size=27`, `subset_step=2`, 4 seeds, full radial/tangential lens distortion):

```shell
zig build ex10 -Doptimize=ReleaseFast
.venv/bin/python -m felix.pydemos.ex10_dic_chal
```

## Verification and parity tests

For the native image-based parity suites, run `scripts/prep_pyvale_examples.py` without `--demos-only` with the pyvale source checkout available at `../pyvale`.

The Zig test suites separate fast synthetic unit tests from lifted `pyvale` parity tests. Run `test-unit` and `test-strain` in Debug or ReleaseSafe, and run the image-based parity suites in `ReleaseSafe`; see `zig build --help` for all targets.

| Command | Purpose |
| --- | --- |
| `zig build test-unit` | Native unit tests and synthetic interpolation, FFT, and optimiser checks. |
| `zig build test-parity -Doptimize=ReleaseSafe` | Lifted `pyvale` 2D DIC parity suite (18 test cases across `ICGN` and `FALM`). |
| `zig build test-strain` | Lifted `pyvale` 2D/3D strain parity suite (30 analytical deformation/formulation cases, partial windows, rank deficiency, and thread equivalence). |
| `zig build test-stereo -Doptimize=ReleaseSafe` | Lifted `pyvale` 3D stereo DIC parity suite (`AFFINE`, incremental, `QUAD`, in-memory `f64` across `ICGN` and `FALM`) plus end-to-end 3D DIC → 3D strain. |

Run the Python API tests and all seven demo comparisons after installing the bindings and preparing the data:

```shell
.venv/bin/python -m pytest
```

Pytest builds the Zig demos in ReleaseSafe and runs both versions with one solver worker to keep reliability-guided subset traversal deterministic. It saves the Zig reference outputs in `out/`. It reuses those outputs while the source and input hash matches and all expected files are present. Set `FELIX_FORCE_ZIG_DEMOS=1` to regenerate the local demo references.

## Benchmarks

Felix includes native Zig benchmark harnesses (`bench-ex04`, `bench-ex02`, `bench-strain`, `bench-stereo`) and Python comparison runners in [`./scripts/`](./scripts/). They compare native `ReleaseFast` Felix with pyvale C++ using the same input data, convergence tolerance and thread count. The DIC runners cap both engines at 24 iterations. Each engine uses its own implementation of stereo initialization.

```shell
.venv/bin/python scripts/compile_benchmarks.py ex04_dic_challenge ex02_plate_with_hole --optimize ReleaseFast
.venv/bin/python scripts/compare_pyvale_bench.py --runs 5 --threads 8
.venv/bin/python scripts/compare_pyvale_strain_bench.py --runs 5 --threads 4 8
.venv/bin/python scripts/compare_pyvale_stereo_bench.py --runs 3 --threads 8
```

Measured on 26 December 2026 on an AMD Ryzen 7 8845HS with Felix `5e0eaa1`, Zig 0.17.1, Lagomath `a9071bf`, and pyvale 2026.11.2. Felix used `ReleaseFast`, `f64` and SIMD enabled. The table reports median wall time over five runs for 2D DIC and strain, and three for stereo. The 2D DIC timings include reading the TIFFs. The stereo and strain timings start with the images and displacement fields in memory, respectively.

| Workload | Threads | Felix (ms) | pyvale C++ (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 2D DIC — `ex04` DIC Challenge 2.0 (1 frame, 3,884 subsets) | 8 | 181.49 | 278.77 | **1.54×** |
| 2D DIC — `ex02` Plate with a hole (11 frames, 13,343 subsets) | 8 | 3,408.89 | 4,492.27 | **1.32×** |
| 2D Strain — `Q4 ALMANSI` (150×150×10 frames) | 4 | 54.49 | 88.68 | **1.63×** |
| 2D Strain — `Q9 HENCKY` (150×150×10 frames) | 8 | 62.65 | 103.18 | **1.65×** |
| 3D Stereo DIC — `ex09` Plate with a hole (11 stereo pairs) | 8 | 6,279.50 | 7,995.26 | **1.27×** |

See [`log/why_zig_is_faster.md`](./log/why_zig_is_faster.md) for a breakdown of the performance differences and suggested C++ optimisations, and [`log/dic2d_toport.md`](./log/dic2d_toport.md) for deferred features (such as GLR/BMP image loading and HRDIC).

## Zig API

The public Zig API entry point is [`src/felix/zig/felix.zig`](./src/felix/zig/felix.zig). Within this repository, examples and tests import it as the `felix` module:

```zig
const felix = @import("felix");
```

Key entry points and types exposed by `felix`:

- **2D DIC**: `felix.correlate2dFiles(...)` and `felix.correlate2dImages(...)` with `felix.Config`, `felix.RoiMask`, `felix.SeedPoint`, and `felix.DicResults`.
- **3D Stereo DIC**: `felix.correlate3dFiles(...)` and `felix.correlate3dImages(...)` with `felix.loadCalibFile(...)` and `felix.Calib`.
- **2D & 3D Strain**: `felix.calculateStrain(...)`, `felix.calculateStrain2dFromDic(...)`, and `felix.calculateStrain3dFromDic(...)` with `felix.StrainConfig`, `felix.PolyOrder`, `felix.StrainForm`, and `felix.StrainResults`.
- **Image and ROI setup**: `felix.readTiff(...)`, `felix.getPixelF64(...)`, `felix.initRectRoiMask(...)`, and `felix.loadRawRoiMask(...)`.
- **Cleanup**: `felix.deinitImage(...)`, `felix.deinitRoiMask(...)`, `felix.deinitDicResults(...)`, and `felix.deinitStrainResults(...)`.

The orchestration entry functions live in [`src/felix/zig/correlate.zig`](./src/felix/zig/correlate.zig) (2D & 3D DIC) and [`src/felix/zig/strain.zig`](./src/felix/zig/strain.zig) (2D & 3D strain).

## Project Layout

Useful locations:

- `src/`: Zig examples (`ex*.zig`), parity/unit tests (`test_*.zig`), benchmarks (`bench_*.zig`), and core Felix source
- `src/felix/zig/`: core Zig DIC, stereo, and strain engine modules
- `src/felix/zig/felix.zig`: public Zig API entry point
- `src/felix/python/`: public Python API implementation
- `src/felix/cython/`: Cython extension and generated C ABI declarations
- `src/felix/pydemos/` and `src/felix/pytests/`: Python demos and parity tests
- `src/felix/c/`: vendored PocketFFT header and thin `extern "C"` wrapper
- `scripts/`: dataset preparation (`prep_pyvale_examples.py`) and benchmark comparison runners
- `data/`: locally generated example and parity test datasets (git-ignored)
- `log/`: engineering notes, performance analysis (`why_zig_is_faster.md`), and deferred feature tracking
- `out/`: Zig and Python demo and benchmark output

## Provenance and Attribution

Felix is an experimental research port inspired by and verified against the [`pyvale`](https://github.com/Computer-Aided-Validation-Laboratory/pyvale) DIC engine developed by the Computer Aided Validation Laboratory. It uses [`lagomath`](https://github.com/Computer-Aided-Validation-Laboratory/lagomath) for linear algebra and bundles [PocketFFT](https://gitlab.mpcdf.mpg.de/mtr/pocketfft) for FFT cross-correlation.
