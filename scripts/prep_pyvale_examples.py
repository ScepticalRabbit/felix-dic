"""Prepare pyvale 2D DIC example and test datasets for Felix."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from pyvale import data, dic, render


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data"


def _save_roi_bytes(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(mask.astype(np.uint8))
    arr.tofile(path)


def _save_meta(meta: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _copy_if_needed(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)
    return dst


def prep_ex02_plate_with_hole() -> None:
    out_dir = DATA_ROOT / "examples" / "ex02_plate_with_hole"
    img_dir = out_dir / "images"
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        print(f"[skip] ex02 already prepared at {out_dir}")
        return

    print("[prep] Generating ex02 plate-with-hole images via pyvale.render...")
    images = render.create_example_images_platehole()
    ref_src = Path(images.cam0_reference)
    def_srcs = (
        sorted(Path(images.cam0_deformed).parent.glob(
            Path(images.cam0_deformed).name
        ))
        if isinstance(images.cam0_deformed, (str, Path))
        else [Path(pp) for pp in images.cam0_deformed]
    )

    ref_dst = _copy_if_needed(ref_src, img_dir / ref_src.name)
    def_dsts = [_copy_if_needed(pp, img_dir / pp.name) for pp in def_srcs]

    roi = dic.RegionOfInterest(ref_src)
    roi.read_yaml(data.dic_ex02_roi())
    roi_path = out_dir / "roi_mask.bin"
    _save_roi_bytes(roi.mask, roi_path)

    with Image.open(ref_dst) as im:
        width, height = im.size

    seed_list = [int(v) for v in np.asarray(roi.seed).ravel().tolist()]
    _save_meta(
        {
            "width": width,
            "height": height,
            "ref": str(ref_dst.relative_to(REPO_ROOT)),
            "def": [str(pp.relative_to(REPO_ROOT)) for pp in def_dsts],
            "roi_mask": str(roi_path.relative_to(REPO_ROOT)),
            "seed": seed_list,
            "subset_size": 31,
            "subset_step": 10,
            "max_displacement": 10,
        },
        meta_path,
    )
    print(f"[done] ex02 prepared ({len(def_dsts)} deformed frames)")


def prep_ex04_dic_challenge() -> None:
    out_dir = DATA_ROOT / "examples" / "ex04_dic_challenge"
    img_dir = out_dir / "images"
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        print(f"[skip] ex04 already prepared at {out_dir}")
        return

    print("[prep] Preparing ex04 DIC Challenge 2.0 images...")
    ref_src = Path(data.dic_chal_2d_ref())
    def_src = Path(data.dic_chal_2d_def())
    ref_dst = _copy_if_needed(ref_src, img_dir / ref_src.name)
    def_dst = _copy_if_needed(def_src, img_dir / def_src.name)

    subset_size = 17
    subset_radius = subset_size // 2
    roi = dic.RegionOfInterest(ref_image=ref_src)
    roi.rect_boundary(
        left=50,
        right=50,
        top=250 - subset_radius,
        bottom=250 - subset_radius,
    )
    roi_path = out_dir / "roi_mask.bin"
    _save_roi_bytes(roi.mask, roi_path)

    with Image.open(ref_dst) as im:
        width, height = im.size

    _save_meta(
        {
            "width": width,
            "height": height,
            "ref": str(ref_dst.relative_to(REPO_ROOT)),
            "def": [str(def_dst.relative_to(REPO_ROOT))],
            "roi_mask": str(roi_path.relative_to(REPO_ROOT)),
            "seed": [3500, 250],
            "subset_size": subset_size,
            "subset_step": 1,
            "max_displacement": 10,
        },
        meta_path,
    )
    print(f"[done] ex04 prepared ({width}x{height})")


def prep_ex06_incremental() -> None:
    out_dir = DATA_ROOT / "examples" / "ex06_incremental"
    img_dir = out_dir / "images"
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        print(f"[skip] ex06 already prepared at {out_dir}")
        return

    print("[prep] Generating ex06 incremental images via pyvale.render...")
    images = render.create_example_images_rigid()
    ref_src = Path(images.cam0_reference)
    def_srcs = (
        sorted(Path(images.cam0_deformed).parent.glob(
            Path(images.cam0_deformed).name
        ))
        if isinstance(images.cam0_deformed, (str, Path))
        else [Path(pp) for pp in images.cam0_deformed]
    )

    ref_dst = _copy_if_needed(ref_src, img_dir / ref_src.name)
    def_dsts = [_copy_if_needed(pp, img_dir / pp.name) for pp in def_srcs]

    roi = dic.RegionOfInterest(ref_src)
    roi.rect_boundary(left=50, right=50, top=50, bottom=50)
    roi_path = out_dir / "roi_mask.bin"
    _save_roi_bytes(roi.mask, roi_path)

    with Image.open(ref_dst) as im:
        width, height = im.size

    _save_meta(
        {
            "width": width,
            "height": height,
            "ref": str(ref_dst.relative_to(REPO_ROOT)),
            "def": [str(pp.relative_to(REPO_ROOT)) for pp in def_dsts],
            "roi_mask": str(roi_path.relative_to(REPO_ROOT)),
            "seed": [100, 100],
            "subset_size": 31,
            "subset_step": 10,
            "max_displacement": 64,
        },
        meta_path,
    )
    print(f"[done] ex06 prepared ({len(def_dsts)} deformed frames)")


def prep_ex11_crack_detection() -> None:
    out_dir = DATA_ROOT / "examples" / "ex11_crack_detection"
    img_dir = out_dir / "images"
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        print(f"[skip] ex11 already prepared at {out_dir}")
        return

    print("[prep] Preparing ex11 crack detection images...")
    ref_src = Path(data.dic_ex11_ref())
    def_src = Path(data.dic_ex11_def())
    ref_dst = _copy_if_needed(ref_src, img_dir / ref_src.name)
    def_dst = _copy_if_needed(def_src, img_dir / def_src.name)

    roi = dic.RegionOfInterest(ref_src)
    roi.read_yaml(data.dic_ex11_roi())
    roi_path = out_dir / "roi_mask.bin"
    _save_roi_bytes(roi.mask, roi_path)

    with Image.open(ref_dst) as im:
        width, height = im.size

    seed_list = [int(v) for v in np.asarray(roi.seed).ravel().tolist()]
    _save_meta(
        {
            "width": width,
            "height": height,
            "ref": str(ref_dst.relative_to(REPO_ROOT)),
            "def": [str(def_dst.relative_to(REPO_ROOT))],
            "roi_mask": str(roi_path.relative_to(REPO_ROOT)),
            "seed": seed_list,
            "subset_size": 31,
            "subset_step": 5,
            "threshold": 0.8,
            "max_displacement": 10,
        },
        meta_path,
    )
    print(f"[done] ex11 prepared ({width}x{height})")


def prep_test_datasets() -> None:
    out_dir = DATA_ROOT / "tests"
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        print(f"[skip] test datasets already prepared at {out_dir}")
        return

    print("[prep] Preparing pyvale 2D DIC test datasets...")
    rigid_dir = out_dir / "plate_rigid"
    hydro_dir = out_dir / "plate_hydro"

    ref0 = Path(data.dic_plate_rigid_cam0_ref())
    def0_pat = data.dic_plate_rigid_cam0_def_small()
    def0_files = (
        sorted(def0_pat)
        if isinstance(def0_pat, list)
        else sorted(Path(def0_pat).parent.glob(Path(def0_pat).name))
    )
    def0_25 = Path(data.dic_plate_rigid_cam0_def_25px())
    def0_50 = Path(data.dic_plate_rigid_cam0_def_50px())

    ref0_dst = _copy_if_needed(ref0, rigid_dir / ref0.name)
    def0_dsts = [_copy_if_needed(pp, rigid_dir / pp.name) for pp in def0_files]
    def25_dst = _copy_if_needed(def0_25, rigid_dir / def0_25.name)
    def50_dst = _copy_if_needed(def0_50, rigid_dir / def0_50.name)

    ref_h = Path(data.dic_plate_with_hydro_cam0_ref())
    def_h_pat = data.dic_plate_with_hydro_cam0_def()
    def_h_files = (
        sorted(def_h_pat)
        if isinstance(def_h_pat, list)
        else sorted(Path(def_h_pat).parent.glob(Path(def_h_pat).name))
    )
    ref_h_dst = _copy_if_needed(ref_h, hydro_dir / ref_h.name)
    def_h_dsts = [
        _copy_if_needed(pp, hydro_dir / pp.name) for pp in def_h_files
    ]

    _save_meta(
        {
            "rigid_ref": str(ref0_dst.relative_to(REPO_ROOT)),
            "rigid_def_small": [
                str(pp.relative_to(REPO_ROOT)) for pp in def0_dsts
            ],
            "rigid_def_25px": str(def25_dst.relative_to(REPO_ROOT)),
            "rigid_def_50px": str(def50_dst.relative_to(REPO_ROOT)),
            "hydro_ref": str(ref_h_dst.relative_to(REPO_ROOT)),
            "hydro_def": [
                str(pp.relative_to(REPO_ROOT)) for pp in def_h_dsts
            ],
        },
        meta_path,
    )
    print("[done] test datasets prepared")


def prep_ex09_stereo_platehole() -> None:
    out_dir = DATA_ROOT / "examples" / "ex09_stereo_platehole"
    img_dir = out_dir / "images"
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        print(f"[skip] ex09 already prepared at {out_dir}")
        return

    print("[prep] Preparing ex09 stereo plate-with-hole images...")
    images = render.create_example_images_platehole()
    ref0_src = Path(images.cam0_reference)
    ref1_src = Path(images.cam1_reference)
    def0_srcs = (
        sorted(Path(images.cam0_deformed).parent.glob(
            Path(images.cam0_deformed).name
        ))
        if isinstance(images.cam0_deformed, (str, Path))
        else [Path(pp) for pp in images.cam0_deformed]
    )
    def1_srcs = (
        sorted(Path(images.cam1_deformed).parent.glob(
            Path(images.cam1_deformed).name
        ))
        if isinstance(images.cam1_deformed, (str, Path))
        else [Path(pp) for pp in images.cam1_deformed]
    )

    ref0_dst = _copy_if_needed(ref0_src, img_dir / ref0_src.name)
    ref1_dst = _copy_if_needed(ref1_src, img_dir / ref1_src.name)
    def0_dsts = [_copy_if_needed(pp, img_dir / pp.name) for pp in def0_srcs]
    def1_dsts = [_copy_if_needed(pp, img_dir / pp.name) for pp in def1_srcs]

    calib_src = Path(data.dic_ex08_stereo_calibration())
    calib_dst = _copy_if_needed(calib_src, out_dir / "calib.txt")

    roi = dic.RegionOfInterest(ref0_src)
    roi.read_yaml(data.dic_ex02_roi())
    roi_path = out_dir / "roi_mask.bin"
    _save_roi_bytes(roi.mask, roi_path)

    with Image.open(ref0_dst) as im:
        width, height = im.size

    seed_list = [int(v) for v in np.asarray(roi.seed).ravel().tolist()]
    _save_meta(
        {
            "width": width,
            "height": height,
            "ref0": str(ref0_dst.relative_to(REPO_ROOT)),
            "ref1": str(ref1_dst.relative_to(REPO_ROOT)),
            "def0": [str(pp.relative_to(REPO_ROOT)) for pp in def0_dsts],
            "def1": [str(pp.relative_to(REPO_ROOT)) for pp in def1_dsts],
            "calib": str(calib_dst.relative_to(REPO_ROOT)),
            "roi_mask": str(roi_path.relative_to(REPO_ROOT)),
            "seed": seed_list,
            "subset_size": 31,
            "subset_step": 10,
            "max_displacement": 10,
        },
        meta_path,
    )
    print(f"[done] ex09 prepared ({len(def0_dsts)} deformed stereo pairs)")


def prep_ex10_dic_chal() -> None:
    out_dir = DATA_ROOT / "examples" / "ex10_dic_chal"
    img_dir = out_dir / "images"
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        print(f"[skip] ex10 already prepared at {out_dir}")
        return

    print("[prep] Preparing ex10 stereo DIC challenge images...")
    ref0_src = Path(data.dic_chal_3d_cam0())
    ref1_src = Path(data.dic_chal_3d_cam1())
    ref0_dst = _copy_if_needed(ref0_src, img_dir / ref0_src.name)
    ref1_dst = _copy_if_needed(ref1_src, img_dir / ref1_src.name)

    calib_src = Path(data.dic_ex10_dic_chal_calibration())
    calib_dst = _copy_if_needed(calib_src, out_dir / "calib.txt")

    roi = dic.RegionOfInterest(ref0_src)
    roi.read_yaml(data.dic_ex10_dic_chal_roi())
    roi_path = out_dir / "roi_mask.bin"
    _save_roi_bytes(roi.mask, roi_path)

    with Image.open(ref0_dst) as im:
        width, height = im.size

    seed_list = [int(v) for v in np.asarray(roi.seed).ravel().tolist()]
    _save_meta(
        {
            "width": width,
            "height": height,
            "ref0": str(ref0_dst.relative_to(REPO_ROOT)),
            "ref1": str(ref1_dst.relative_to(REPO_ROOT)),
            "calib": str(calib_dst.relative_to(REPO_ROOT)),
            "roi_mask": str(roi_path.relative_to(REPO_ROOT)),
            "seed": seed_list,
            "subset_size": 27,
            "subset_step": 2,
        },
        meta_path,
    )
    print(f"[done] ex10 prepared ({width}x{height})")


def prep_stereo_test_datasets() -> None:
    out_dir = DATA_ROOT / "tests"
    meta_path = out_dir / "stereo_meta.json"
    if meta_path.exists():
        print(f"[skip] stereo test datasets already prepared at {out_dir}")
        return

    print("[prep] Preparing pyvale 3D stereo DIC test datasets...")
    rigid_dir = out_dir / "plate_rigid"

    ref0 = Path(data.dic_plate_rigid_cam0_ref())
    ref1 = Path(data.dic_plate_rigid_cam1_ref())
    def0_pat = data.dic_plate_rigid_cam0_def_small()
    def1_pat = data.dic_plate_rigid_cam1_def_small()
    def0_files = (
        sorted(def0_pat)
        if isinstance(def0_pat, list)
        else sorted(Path(def0_pat).parent.glob(Path(def0_pat).name))
    )
    def1_files = (
        sorted(def1_pat)
        if isinstance(def1_pat, list)
        else sorted(Path(def1_pat).parent.glob(Path(def1_pat).name))
    )

    ref0_dst = _copy_if_needed(ref0, rigid_dir / ref0.name)
    ref1_dst = _copy_if_needed(ref1, rigid_dir / ref1.name)
    def0_dsts = [_copy_if_needed(pp, rigid_dir / pp.name) for pp in def0_files]
    def1_dsts = [_copy_if_needed(pp, rigid_dir / pp.name) for pp in def1_files]

    pyvale_test_dir = REPO_ROOT.parent / "pyvale" / "tests" / "dic"
    calib_hole_dst = _copy_if_needed(
        pyvale_test_dir / "calib_hole.txt",
        out_dir / "calib_hole.txt",
    )
    calib_rigid_dst = _copy_if_needed(
        pyvale_test_dir / "calib_rigid.txt",
        out_dir / "calib_rigid.txt",
    )

    _save_meta(
        {
            "rigid_ref0": str(ref0_dst.relative_to(REPO_ROOT)),
            "rigid_ref1": str(ref1_dst.relative_to(REPO_ROOT)),
            "rigid_def0_small": [
                str(pp.relative_to(REPO_ROOT)) for pp in def0_dsts
            ],
            "rigid_def1_small": [
                str(pp.relative_to(REPO_ROOT)) for pp in def1_dsts
            ],
            "calib_hole": str(calib_hole_dst.relative_to(REPO_ROOT)),
            "calib_rigid": str(calib_rigid_dst.relative_to(REPO_ROOT)),
        },
        meta_path,
    )
    print("[done] stereo test datasets prepared")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demos-only",
        action="store_true",
        help="Prepare the demo inputs without the separate native parity fixtures.",
    )
    args = parser.parse_args()

    prep_ex02_plate_with_hole()
    prep_ex04_dic_challenge()
    prep_ex06_incremental()
    prep_ex09_stereo_platehole()
    prep_ex10_dic_chal()
    prep_ex11_crack_detection()
    if not args.demos_only:
        prep_test_datasets()
        prep_stereo_test_datasets()


if __name__ == "__main__":
    main()
