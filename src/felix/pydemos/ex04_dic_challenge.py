"""Measure displacement for the DIC Challenge 2.0 image pair."""

import numpy as np

import felix

from ._inputs import dic_config, load_inputs, save_config


def main():
    name = "ex04_dic_challenge"
    meta, roi = load_inputs(name)
    config = dic_config(meta, single_seed=True)
    config["save"] = save_config(name, "dic_results_")
    result = felix.correlate2d_files([meta["ref"], meta["def"][0]], roi, config)
    valid = np.isfinite(result.v)
    max_v = np.max(np.abs(result.v[valid]), initial=0.0)
    print(
        f"{name}: subsets={result.num_ss}, valid={valid.sum()}, max|v|={max_v:.6f} px"
    )


if __name__ == "__main__":
    main()
