import json
from os import environ
from pathlib import Path

import numpy as np


def load_inputs(name):
    metadata = json.loads((Path("data/examples") / name / "meta.json").read_text())
    roi = np.fromfile(metadata["roi_mask"], dtype=np.uint8)
    roi = roi.reshape(metadata["height"], metadata["width"])
    return metadata, roi


def demo_threads(default=0):
    return int(environ.get("FELIX_DEMO_THREADS", default))


def dic_config(metadata, *, single_seed=False):
    points = list(zip(metadata["seed"][::2], metadata["seed"][1::2], strict=True))
    config = {
        "num_threads": demo_threads(),
        "subset_size": metadata["subset_size"],
        "subset_step": metadata["subset_step"],
        "seeds": [{"x": x, "y": y} for x, y in (points[:1] if single_seed else points)],
    }
    if "max_displacement" in metadata:
        config["max_disp"] = metadata["max_displacement"]
    return config


def save_config(name, prefix):
    return {"output_results": True, "basepath": f"out/py_{name}", "prefix": prefix}


def write_stereo_csv(name, result):
    directory = Path("out") / f"py_{name}"
    directory.mkdir(parents=True, exist_ok=True)
    header = (
        "subset_x,subset_y,disp_u,disp_v,disparity_u,disparity_v,"
        "x_mm,y_mm,z_mm,u_mm,v_mm,w_mm,converged,stereo_converged,"
        "cost,stereo_cost,num_iter,stereo_num_iter,epi_dist_px"
    )
    formats = [
        "%d",
        "%d",
        *(["%.12f"] * 10),
        "%d",
        "%d",
        "%.12f",
        "%.12f",
        "%d",
        "%d",
        "%.12f",
    ]
    for frame in range(result.num_frames):
        fields = (
            result.u,
            result.v,
            result.disparity_u,
            result.disparity_v,
            result.x_mm,
            result.y_mm,
            result.z_mm,
            result.u_mm,
            result.v_mm,
            result.w_mm,
            result.converged,
            result.stereo_converged,
            result.cost,
            result.stereo_cost,
            result.niter,
            result.stereo_niter,
            result.epi_dist_px,
        )
        columns = np.column_stack(
            (result.ss_x, result.ss_y, *(field[frame] for field in fields))
        )
        np.savetxt(
            directory / f"stereo_{frame}.csv",
            columns,
            delimiter=",",
            fmt=formats,
            header=header,
            comments="",
        )
