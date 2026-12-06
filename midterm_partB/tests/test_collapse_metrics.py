"""Checks for collapse_metrics.py against cases with a known answer.
Run from midterm_partB/:  uv run python tests/test_collapse_metrics.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collapse_metrics import (alignment, collapse_report, dimension_std, effective_rank, normalize,  # noqa: E402
                              uniformity)

DIM = 128


def sphere(n, dim=DIM, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return normalize(torch.randn(n, dim, generator=generator))


def check(name, got, want, tolerance):
    got, want = float(got), float(want)
    assert abs(got - want) <= tolerance, f"{name}: got {got:.4f}, want {want:.4f} +- {tolerance}"
    print(f"ok  {name}: {got:.4f} (expected {want:.4f})")


def test_alignment_known_values():
    z = sphere(2000)
    check("alignment of identical views", alignment(z, z), 0.0, 1e-6)
    check("alignment of opposite views", alignment(z, -z), 4.0, 1e-5)
    check("alignment of independent views (2 - 2 cos, cos ~ 0)", alignment(z, sphere(2000, seed=1)), 2.0, 0.02)
    check("alignment ignores vector length", alignment(z, 7.0 * z), 0.0, 1e-5)
    orthogonal = torch.eye(4)
    check("alignment of orthogonal pairs", alignment(orthogonal, orthogonal.roll(1, dims=1)), 2.0, 1e-6)


def test_uniformity_known_values():
    # For random points on the unit sphere the squared distance is 2 - 2c with c ~ N(0, 1/d), so
    # log E exp(-2 (2 - 2c)) = -4 + 8 / d. The limit is -4, and at d = 128 the exact value is -3.9375.
    check("uniformity of random points on the sphere, d = 128 (-4 + 8 / d)", uniformity(sphere(3000)), -4 + 8 / DIM, 0.02)
    collapsed = torch.ones(500, DIM)
    check("uniformity of fully collapsed points (0)", uniformity(collapsed), 0.0, 1e-6)
    line = torch.stack([torch.cos(torch.linspace(0, 6.28, 800)), torch.sin(torch.linspace(0, 6.28, 800))], dim=1)
    padded = torch.cat([line, torch.zeros(800, DIM - 2)], dim=1)
    assert uniformity(padded) > uniformity(sphere(800)), "a circle is less uniform than the full sphere"
    print(f"ok  uniformity orders spread above a circle: {float(uniformity(sphere(800))):.3f} < {float(uniformity(padded)):.3f}")
    two_points = torch.tensor([[1.0, 0.0], [0.0, 1.0]])  # squared distance 2, one pair
    check("uniformity of two orthogonal points = -2 * 2", uniformity(two_points), -4.0, 1e-5)


def test_uniformity_subsampling_is_deterministic_and_close():
    z = sphere(9000)
    first, second = uniformity(z, max_points=2048), uniformity(z, max_points=2048)
    assert float(first) == float(second), "the subset must be deterministic"
    check("subsampled uniformity close to the full value", first, uniformity(z, max_points=9000), 0.02)


def test_dimension_std():
    z = sphere(20000)
    std = dimension_std(z)
    check("dimension std of evenly spread points = 1 / sqrt(d)", std.mean(), 1 / math.sqrt(DIM), 0.0005)
    collapsed = dimension_std(torch.ones(100, DIM) + 1e-6 * torch.randn(100, DIM))
    assert collapsed.max() < 1e-4, "collapsed points must have coordinate std near 0"
    print(f"ok  collapsed points have dimension std {float(collapsed.max()):.1e}")
    half = torch.cat([torch.randn(5000, 4), torch.zeros(5000, 4) + 1e-3 * torch.randn(5000, 4)], dim=1)
    std_half = dimension_std(half)
    assert std_half[:4].min() > 0.2 and std_half[4:].max() < 0.1, "dimensional collapse must show as small coordinates"
    print("ok  coordinates that carry no information show a small std")


def test_effective_rank():
    check("effective rank of isotropic data is close to d", effective_rank(torch.randn(8000, 64)), 64, 3.0)
    line = torch.randn(1000, 1) * torch.randn(1, 64) + 1e-6 * torch.randn(1000, 64)
    check("effective rank of data on a line is 1", effective_rank(line), 1.0, 0.01)
    k = 8
    basis = torch.linalg.qr(torch.randn(64, k))[0]  # k orthonormal directions
    flat = torch.randn(5000, k) @ basis.T
    flat = flat / flat.std(dim=0)  # equalise the scales so the k directions carry equal weight
    check("effective rank of data in an 8-dimensional subspace", effective_rank(flat), k, 0.8)
    assert effective_rank(torch.randn(5000, 64) * torch.linspace(1, 0.01, 64)) < 60, "uneven spectrum has a smaller rank"
    print("ok  a decaying spectrum has an effective rank below d")


def test_effective_rank_ignores_a_large_common_offset():
    """ReLU features are not centred, so the rank must be measured after subtracting the mean.

    Without centring, a big constant offset becomes one dominant singular value and the rank reads about 1.
    """
    offset = 10.0 + torch.randn(8000, 64)
    check("effective rank with a large mean offset is still close to d", effective_rank(offset), 64, 3.0)


def test_uniformity_subset_covers_the_whole_ordered_dataset():
    """A sorted dataset (like a validation set ordered by class) must not be judged from its first rows."""
    collapsed_first = torch.cat([torch.ones(6000, DIM), sphere(6000)])
    subset_value = float(uniformity(collapsed_first, max_points=1024))
    assert subset_value < -0.5, f"a subset of only the collapsed block would read 0, got {subset_value:.3f}"
    check("uniformity of an ordered dataset uses rows from every part", subset_value, float(uniformity(collapsed_first, max_points=12000)), 0.25)


def test_report_keys_and_finiteness():
    z1, z2 = sphere(500), sphere(500, seed=3)
    report = collapse_report(z1, z2, torch.randn(500, 64))
    assert set(report) == {"alignment", "uniformity", "dim_std_mean", "dim_std_min", "dim_std_reference",
                           "effective_rank_z", "effective_rank_h"}
    assert all(math.isfinite(value) for value in report.values())
    check("report reference is 1 / sqrt(d)", report["dim_std_reference"], 1 / math.sqrt(DIM), 1e-9)
    print("ok  report has the 7 expected keys, all finite")


if __name__ == "__main__":
    for test in (test_alignment_known_values, test_uniformity_known_values,
                 test_uniformity_subsampling_is_deterministic_and_close, test_dimension_std, test_effective_rank,
                 test_effective_rank_ignores_a_large_common_offset, test_uniformity_subset_covers_the_whole_ordered_dataset,
                 test_report_keys_and_finiteness):
        print(f"\n== {test.__name__}")
        test()
    print("\nALL COLLAPSE METRIC TESTS PASSED")
