"""Measure planar displacement around a hole in a loaded plate."""

import felix

from ._inputs import dic_config, load_inputs, save_config


def main():
    name = "ex02_plate_with_hole"
    meta, roi = load_inputs(name)
    config = dic_config(meta)
    config["save"] = save_config(name, "dic_results_")
    result = felix.correlate2d_files([meta["ref"], *meta["def"]], roi, config)
    print(f"{name}: frames={result.num_frames}, subsets={result.num_ss}")


if __name__ == "__main__":
    main()
