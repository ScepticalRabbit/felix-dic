"""Calculate planar Almansi strain from the plate-hole displacement sequence."""

import felix

from ._inputs import demo_threads, dic_config, load_inputs, save_config


def main():
    name = "ex03_plate_with_hole_strain"
    meta, roi = load_inputs("ex02_plate_with_hole")
    dic = felix.correlate2d_files([meta["ref"], *meta["def"]], roi, dic_config(meta))
    result = felix.calculate_strain(
        dic,
        {
            "window_size": 5,
            "poly_order": "q4",
            "form": "almansi",
            "num_threads": demo_threads(),
            "save": save_config(name, "strain_dic_results_"),
        },
    )
    print(
        f"{name}: frames={result.num_frames}, grid={result.nss_x}x{result.nss_y}, "
        f"valid_last={result.valid_window[-1].sum()}"
    )


if __name__ == "__main__":
    main()
