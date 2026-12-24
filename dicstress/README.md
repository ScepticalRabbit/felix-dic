# `dicstress` — Large-Deformation Plasticity Stress-Test Suite for Felix DIC

`dicstress` is a synthetic 2D and 3D stereo DIC benchmark and accuracy verification suite built with [`rabbit-fem`](https://github.com/Computer-Aided-Validation-Laboratory/rabbit-fem) (finite-strain isotropic plasticity) and [`riley-raster`](https://github.com/Computer-Aided-Validation-Laboratory/riley-raster) (procedural Perlin speckles, global illumination gradients via `ShaderPipe`, and exact pixel-space `NodalShader` ground truth).

All generated meshes, Exodus files, rendered TIFFs, CSVs, and compiled binaries live in `./dicstress/out/` (or `./dicstress/run_dicstress`) and are git-ignored.

## Prerequisites

- **Zig 0.17.1** + system `libtiff` (to compile Felix)
- **Python 3.11+** environment (e.g. `.venv`) with `rabbit-fem`, `riley-raster`, `numpy`, `scipy`, `pillow`, and `matplotlib` installed.

## 1. Compile the Felix Binary

Build the optimised `ReleaseFast` binary into `./dicstress/run_dicstress`:

```shell
.venv/bin/python dicstress/compile_felix.py
```

Optional build flags: `--simd-width 8`, `--rg-simd-width 4`, `--bspline-simd outer|inner`.

## 2. 2D Plane-Stress Workflow

```shell
# 1. Generate 2D QUAD8 mesh and solve tension + tension_shear plasticity (4 threads)
.venv/bin/python dicstress/run_fe_2d.py --threads 4

# 2. Render 5 MPx pinhole speckle images (4px Perlin [0.2, 0.8] + lighting gradient)
.venv/bin/python dicstress/run_riley_2d_speckle.py --threads 4

# 3. Render exact undeformed-coordinate pixel displacement ground-truth CSVs
.venv/bin/python dicstress/run_riley_2d_disp.py --threads 4

# 4. Add DIC Challenge 2.0 heteroscedastic noise (1–8 GL)
.venv/bin/python dicstress/run_addnoise_2d.py

# 5. Run Felix across all strategies and compute accuracy + performance CSVs
.venv/bin/python dicstress/run_dicstress_2d.py --runs 3 --all-solvers --save-csvs
.venv/bin/python scripts/bench_dicstress.py --runs 3
```

Outputs:
- `dicstress/out/dicstress_accuracy.csv`: `RMSE_u`, `RMSE_v`, `RMSE_mag`, bias, std, quartiles, `p95`/`p99`, `max_err` vs `_disptruth` (excluding subsets within `subset_size // 2` of the ROI boundary).
- `dicstress/out/dicstress_perf.csv`: 3-run median/min/max wall times and speedup vs scalar `reliability`.

## 3. 3D Stereo Workflow (20° Off-Axis Camera + Out-of-Plane Plasticity)

```shell
# 1. Generate 3D HEX20 mesh and solve 3D tension + tension_shear (with disp_z bending)
.venv/bin/python dicstress/run_fe_3d.py --threads 4

# 2. Render 20deg off-axis stereo pairs and export dicstress/out/calib_stereo.txt
.venv/bin/python dicstress/run_riley_3d_speckle.py --threads 4

# 3. Render exact 3D world-space (u_mm, v_mm, w_mm) ground-truth CSVs on cam0
.venv/bin/python dicstress/run_riley_3d_disp.py --threads 4

# 4. Add DIC Challenge 2.0 heteroscedastic noise to stereo TIFFs
.venv/bin/python dicstress/run_addnoise_3d.py

# 5. Run Felix 3D stereo across all strategies
.venv/bin/python dicstress/run_dicstress_3d.py --runs 3 --all-solvers --save-csvs
```

## Directory Layout

- `mesh2d_holeplate.geo`, `platehole2d_plas_{tension,tension_shear}.i`: 2D plane-stress plasticity FE inputs
- `mesh3d_holeplate.geo`, `platehole3d_plas_{tension,tension_shear}.i`: 3D plasticity FE inputs (with out-of-plane `disp_z`)
- `run_fe_{2d,3d}.py`: Gmsh + `rabbit-fem` runners
- `run_riley_{2d,3d}_speckle.py`: Riley procedural Perlin + `ShaderPipe` lighting-gradient renderers (3D also exports `calib_stereo.txt`)
- `run_riley_{2d,3d}_disp.py`: Riley `NodalShader` ground-truth displacement CSV renderers
- `run_addnoise_{2d,3d}.py`: DIC Challenge 2.0 heteroscedastic noise injectors
- `compile_felix.py` & `run_dicstress.py`: Felix binary builder and benchmark orchestrator
- `out/`: git-ignored directory for all generated meshes, Exodus files, TIFFs, and CSVs
