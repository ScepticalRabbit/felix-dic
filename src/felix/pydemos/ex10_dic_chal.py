"""Reconstruct the DIC Challenge 1.0 reference surface from stereo images."""

from time import perf_counter

import numpy as np

import felix

from ._inputs import demo_threads, dic_config, load_inputs, write_stereo_csv


def main():
    name = "ex10_dic_chal"
    meta, roi = load_inputs(name)
    config = dic_config(meta)
    config.update(seed_strategy="fft_single_win", num_threads=demo_threads(8))
    start = perf_counter()
    result = felix.correlate3d_files(
        [meta["ref0"]] * 2, [meta["ref1"]] * 2, roi, meta["calib"], config
    )
    elapsed = perf_counter() - start
    write_stereo_csv(name, result)
    z = result.z_mm[0]
    valid = ~np.isnan(z)
    print(
        f"{name}: {valid.sum()}/{result.num_ss} valid subsets | "
        f"z_mm=[{np.min(z[valid], initial=np.inf):.2f}, "
        f"{np.max(z[valid], initial=-np.inf):.2f}] | {1000 * elapsed:.2f} ms"
    )


if __name__ == "__main__":
    main()
