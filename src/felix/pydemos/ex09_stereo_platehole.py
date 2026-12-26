"""Measure stereo displacement and surface Almansi strain around a hole."""

from time import perf_counter

import felix

from ._inputs import (
    demo_threads,
    dic_config,
    load_inputs,
    save_config,
    write_stereo_csv,
)


def main():
    name = "ex09_stereo_platehole"
    meta, roi = load_inputs(name)
    config = dic_config(meta, single_seed=True)
    threads = demo_threads(4)
    config["num_threads"] = threads
    start = perf_counter()
    dic = felix.correlate3d_files(
        [meta["ref0"], *meta["def0"]],
        [meta["ref1"], *meta["def1"]],
        roi,
        meta["calib"],
        config,
    )
    dic_end = perf_counter()
    felix.calculate_strain(
        dic,
        {
            "window_size": 5,
            "poly_order": "q9",
            "form": "almansi",
            "num_threads": threads,
            "save": save_config(name, "strain_"),
        },
    )
    strain_end = perf_counter()
    write_stereo_csv(name, dic)
    print(
        f"{name}: {dic.num_frames} frames, {dic.num_ss} subsets | "
        f"stereo DIC: {1000 * (dic_end - start):.2f} ms | "
        f"3D strain: {1000 * (strain_end - dic_end):.2f} ms"
    )


if __name__ == "__main__":
    main()
