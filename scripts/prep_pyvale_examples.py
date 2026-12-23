"""Prepare pyvale 2D DIC example and test datasets for Felix."""

from __future__ import annotations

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


def main() -> None:
    prep_ex02_plate_with_hole()
    prep_ex04_dic_challenge()
    prep_ex06_incremental()
    prep_ex11_crack_detection()
    prep_test_datasets()


if __name__ == "__main__":
    main()
