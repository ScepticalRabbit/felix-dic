"""Catalog of Felix native benchmarks and build targets."""

from __future__ import annotations

BENCHMARKS = (
    "ex04_dic_challenge",
    "ex02_plate_with_hole",
)

BENCHMARK_SOURCES = {
    "ex04_dic_challenge": "src/bench_ex04_dic_challenge.zig",
    "ex02_plate_with_hole": "src/bench_ex02_plate_with_hole.zig",
}


def binary_name(name: str, optimize: str = "ReleaseFast") -> str:
    return f"bench_{name}_{optimize.lower()}"
