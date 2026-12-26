"""Measure a displacement sequence with a reference update at every frame."""

import felix

from ._inputs import dic_config, load_inputs, save_config


def main():
    name = "ex06_incremental"
    meta, roi = load_inputs(name)
    config = dic_config(meta, single_seed=True)
    config.update(
        incremental_cond="image",
        incremental_val=1.0,
        save=save_config(name, "results_inc_"),
    )
    result = felix.correlate2d_files([meta["ref"], *meta["def"]], roi, config)
    print(f"{name}: frames={result.num_frames}, subsets={result.num_ss}")


if __name__ == "__main__":
    main()
