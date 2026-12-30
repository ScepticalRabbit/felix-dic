"""Run the native demos to supply cached gold for Python demo parity."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path.cwd()
CASES = {
    "ex02_plate_with_hole": "ex02",
    "ex03_plate_with_hole_strain": "ex03",
    "ex04_dic_challenge": "ex04",
    "ex06_incremental": "ex06",
    "ex09_stereo_platehole": "ex09",
    "ex10_dic_chal": "ex10",
    "ex11_crack_detection": "ex11",
}


# Concurrent reliability scans can visit subsets in a different order between runs.
# A single worker gives both executables the same seed propagation order.
DEMO_ENV = {**os.environ, "FELIX_DEMO_THREADS": "1"}


def _run(command):
    result = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=False, env=DEMO_ENV
    )
    if result.returncode:
        pytest.fail(
            f"{' '.join(command)} exited with {result.returncode}\n"
            f"{result.stdout}{result.stderr}"
        )
    return result.stdout


def _expected_outputs(name):
    dataset = "ex02_plate_with_hole" if CASES[name] == "ex03" else name
    path = ROOT / "data" / "examples" / dataset / "meta.json"
    meta = json.loads(path.read_text())
    prefixes = {
        "ex02": "dic_results_",
        "ex04": "dic_results_",
        "ex06": "results_inc_",
        "ex11": "dic_results_",
    }
    demo = CASES[name]
    if demo == "ex03":
        return {f"strain_dic_results_frame_{i:04}.csv" for i in range(len(meta["def"]))}
    if demo == "ex09":
        return {
            filename
            for i in range(1 + len(meta["def0"]))
            for filename in (f"stereo_{i}.csv", f"strain_frame_{i:04}.csv")
        }
    if demo == "ex10":
        return {"stereo_0.csv", "stereo_1.csv"}

    paths = meta["def"][:1] if demo in {"ex04", "ex11"} else meta["def"]
    return {f"{prefixes[demo]}{Path(path).name.split('.', 1)[0]}.csv" for path in paths}


def _output_files(directory):
    return {
        str(path.relative_to(directory))
        for path in directory.rglob("*.csv")
        if path.is_file() and path.stat().st_size
    }


def _zig_demo_hash(zig, command):
    digest = hashlib.sha256()
    digest.update(_run([*zig, "version"]).encode())
    digest.update(json.dumps(command).encode())
    digest.update(DEMO_ENV["FELIX_DEMO_THREADS"].encode())
    lagomath = ROOT.parent / "lagomath"
    paths = [
        ROOT / "build.zig",
        ROOT / "build.zig.zon",
        *ROOT.joinpath("src").rglob("*.zig"),
        *ROOT.joinpath("src", "felix", "c").rglob("*"),
        *ROOT.joinpath("data", "examples").rglob("*"),
        lagomath / "build.zig",
        lagomath / "build.zig.zon",
        *lagomath.joinpath("src").rglob("*.zig"),
    ]
    for path in sorted(path for path in paths if path.is_file()):
        relative = path.relative_to(ROOT.parent).as_posix()
        digest.update(f"\0{relative}\0{path.stat().st_size}\0".encode())
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


def _select_zig_runner() -> list[str]:
    try:
        from lagobind.toolchain import (
            ZigUnavailableError,
            select_zig_runner,
        )
    except ModuleNotFoundError:
        zig_path = shutil.which("zig")
        if zig_path is None:
            pytest.skip("Zig is unavailable for demo parity")
        return [zig_path]
    try:
        return select_zig_runner()
    except ZigUnavailableError as err:
        pytest.skip(f"Zig is unavailable for demo parity: {err}")


@pytest.fixture(scope="session")
def zig_demo_gold():
    if not (ROOT / "build.zig").is_file():
        pytest.skip("Felix native sources are unavailable")
    missing = [
        name
        for name, demo in CASES.items()
        if demo != "ex03"
        and not (ROOT / "data" / "examples" / name / "meta.json").is_file()
    ]
    if missing:
        message = (
            "Prepare demo data with scripts/prep_pyvale_examples.py --demos-only "
            f"(missing {', '.join(missing)})"
        )
        if os.environ.get("CI") == "true":
            pytest.fail(message)
        pytest.skip(message)
    zig = _select_zig_runner()

    expected = {name: _expected_outputs(name) for name in CASES}
    assert all(expected.values()), "Each native demo must produce at least one CSV"
    command = [
        *zig,
        "build",
        "run-all-demos",
        "-j1",
        "-Doptimize=ReleaseSafe",
        "-Dsimd=on",
    ]
    signature = _zig_demo_hash(zig, command)
    output = ROOT / "out"
    stamp = output / ".zig_demos.sha256"
    if (
        os.environ.get("FELIX_FORCE_ZIG_DEMOS") != "1"
        and stamp.is_file()
        and stamp.read_text().strip() == signature
        and all(
            _output_files(output / name) == files for name, files in expected.items()
        )
    ):
        print("Reusing cached Zig demo gold.")
        return expected

    print("Building and running Zig demos for parity.")
    stamp.unlink(missing_ok=True)
    for name in expected:
        directory = output / name
        if directory.exists():
            shutil.rmtree(directory)
    _run(command)
    for name, files in expected.items():
        actual = _output_files(output / name)
        assert actual == files, f"Unexpected Zig output files for {name}"
    pending = stamp.with_suffix(".tmp")
    pending.write_text(f"{signature}\n")
    pending.replace(stamp)
    return expected


def _compare_csv(native_path, python_path):
    with native_path.open(newline="") as native, python_path.open(newline="") as python:
        headers = next(csv.reader(native)), next(csv.reader(python))
        assert headers[0] == headers[1], native_path.name
        gold = np.loadtxt(native, delimiter=",", ndmin=2)
        actual = np.loadtxt(python, delimiter=",", ndmin=2)
    assert gold.shape == actual.shape, native_path.name
    assert gold.size, native_path.name

    exact = {
        "subset_x",
        "subset_y",
        "converged",
        "stereo_converged",
        "num_iter",
        "stereo_num_iter",
    }
    # Allow one unit of CSV rounding plus the float64 conversion of both values.
    atol = 1e-12 if native_path.name.startswith("stereo_") else 1e-8
    rtol = 2 * np.finfo(gold.dtype).eps
    columns = [name for name in headers[0] if name]
    assert len(columns) == gold.shape[1], native_path.name
    for column, name in enumerate(columns):
        label = f"{native_path.name}, {name}"
        if name in exact:
            np.testing.assert_array_equal(
                actual[:, column], gold[:, column], err_msg=label
            )
        else:
            np.testing.assert_allclose(
                actual[:, column],
                gold[:, column],
                rtol=rtol,
                atol=atol,
                equal_nan=True,
                err_msg=label,
            )


@pytest.mark.parametrize("name", CASES)
def test_python_demo_matches_zig(name, zig_demo_gold):
    output = ROOT / "out"
    python_dir = output / f"py_{name}"
    if python_dir.exists():
        shutil.rmtree(python_dir)
    _run([sys.executable, "-m", f"felix.pydemos.{name}"])
    expected = zig_demo_gold[name]
    assert _output_files(python_dir) == expected
    for filename in sorted(expected):
        _compare_csv(output / name / filename, python_dir / filename)
