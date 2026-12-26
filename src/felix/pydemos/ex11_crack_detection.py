"""Measure displacement across a crack in the DIC image pair."""

import numpy as np

import felix

from ._inputs import dic_config, load_inputs, save_config


def main():
    name = "ex11_crack_detection"
    meta, roi = load_inputs(name)
    config = dic_config(meta)
    config.update(threshold=meta["threshold"], save=save_config(name, "dic_results_"))
    result = felix.correlate2d_files([meta["ref"], meta["def"][0]], roi, config)
    print(f"{name}: subsets={result.num_ss}, valid={np.isfinite(result.u).sum()}")


if __name__ == "__main__":
    main()
