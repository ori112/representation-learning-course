"""Checks for losses.py. Run from midterm_partB/:  uv run python tests/test_losses.py

The reference implementations below follow the handout formulas literally, with one Python loop
per anchor in float64. They share no code with losses.py, so agreement means the vectorised
versions compute the same quantity.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from losses import (contrastive_loss, nt_logistic_loss, nt_xent_loss, pair_similarities,  # noqa: E402
                    semi_hard_mask, triplet_loss)


def cosine_matrix(z1, z2):
    """Plain float64 cosine similarity of the 2N stacked views."""
    views = torch.cat([z1, z2]).double()
    views = views / views.norm(dim=1, keepdim=True)
    return views @ views.T


def reference(z1, z2, per_anchor):
    """Average per_anchor(i, j, s, negatives) over all 2N anchors. j is the positive of i."""
    n = z1.shape[0]
    s = cosine_matrix(z1, z2)
    total = 0.0
    for i in range(2 * n):
        j = (i + n) % (2 * n)
        negatives = [k for k in range(2 * n) if k != i and k != j]
        total += per_anchor(i, j, s, negatives)
    return total / (2 * n)


def reference_nt_xent(z1, z2, temperature):
    def per_anchor(i, j, s, negatives):
        denominator = sum(math.exp(s[i, k] / temperature) for k in range(s.shape[0]) if k != i)
        return -math.log(math.exp(s[i, j] / temperature) / denominator)
    return reference(z1, z2, per_anchor)


def reference_nt_logistic(z1, z2, temperature, semi_hard=False, window=0.2):
    def log_sigmoid(x):
        return -math.log(1 + math.exp(-x))
    def per_anchor(i, j, s, negatives):
        if semi_hard:
            negatives = [k for k in negatives if s[i, j] - window < s[i, k] < s[i, j]]
        positive_term = -log_sigmoid(s[i, j] / temperature)
        if not negatives:
            return positive_term
        return positive_term - sum(log_sigmoid(-s[i, k] / temperature) for k in negatives) / len(negatives)
    return reference(z1, z2, per_anchor)


def reference_triplet(z1, z2, margin, semi_hard=False):
    def per_anchor(i, j, s, negatives):
        if semi_hard:
            negatives = [k for k in negatives if s[i, j] - margin < s[i, k] < s[i, j]]
        if not negatives:
            return 0.0
        return sum(max(0.0, s[i, k] - s[i, j] + margin) for k in negatives) / len(negatives)
    return reference(z1, z2, per_anchor)


def random_views(n=6, dim=16, noise=0.5, seed=0):
    """Two noisy views of n random directions, so positives are similar but not identical."""
    generator = torch.Generator().manual_seed(seed)
    base = torch.randn(n, dim, generator=generator)
    return base + noise * torch.randn(n, dim, generator=generator), base + noise * torch.randn(n, dim, generator=generator)


def check(name, got, want, tolerance=1e-5):
    got, want = float(got), float(want)
    assert abs(got - want) < tolerance, f"{name}: got {got:.8f}, want {want:.8f}"
    print(f"ok  {name}: {got:.6f}")


def test_against_handout_formulas():
    z1, z2 = random_views()
    for temperature in (0.05, 0.2, 0.5):
        check(f"nt_xent tau={temperature}", nt_xent_loss(z1, z2, temperature), reference_nt_xent(z1, z2, temperature))
        for semi_hard in (False, True):
            check(f"nt_logistic tau={temperature} semi_hard={semi_hard}",
                  nt_logistic_loss(z1, z2, temperature, semi_hard), reference_nt_logistic(z1, z2, temperature, semi_hard))
    for margin in (0.1, 0.5, 1.0):
        for semi_hard in (False, True):
            check(f"triplet m={margin} semi_hard={semi_hard}",
                  triplet_loss(z1, z2, margin, semi_hard), reference_triplet(z1, z2, margin, semi_hard))


def test_against_handout_formulas_on_hard_views():
    """Heavy noise in few dimensions: positives overlap with negatives, so every term is non-trivial.

    On the easy views above several losses are near zero, where two wrong implementations could
    still agree. Here each reference value must be clearly above zero.
    """
    z1, z2 = random_views(n=12, dim=6, noise=2.5, seed=3)
    for temperature in (0.05, 0.2, 0.5):
        for name, got, want in (
            (f"nt_xent tau={temperature}", nt_xent_loss(z1, z2, temperature), reference_nt_xent(z1, z2, temperature)),
            (f"nt_logistic tau={temperature}", nt_logistic_loss(z1, z2, temperature), reference_nt_logistic(z1, z2, temperature)),
            (f"nt_logistic semi-hard tau={temperature}", nt_logistic_loss(z1, z2, temperature, True),
             reference_nt_logistic(z1, z2, temperature, True)),
        ):
            assert float(want) > 0.05, f"{name} is too small to be a useful check: {float(want)}"
            check(name, got, want)
    for margin in (0.1, 0.5, 1.0):
        for semi_hard in (False, True):
            want = reference_triplet(z1, z2, margin, semi_hard)
            assert want > 0.01, f"triplet m={margin} semi_hard={semi_hard} is too small: {want}"
            check(f"triplet m={margin} semi_hard={semi_hard}", triplet_loss(z1, z2, margin, semi_hard), want)


def test_known_values_for_identical_orthogonal_views():
    """Four images as orthogonal unit vectors, both views identical: s_ip = 1, every negative s = 0."""
    z = torch.eye(4)
    n, temperature = 4, 0.2
    expected_xent = -math.log(math.exp(1 / temperature) / (math.exp(1 / temperature) + 2 * n - 2))
    check("nt_xent known value", nt_xent_loss(z, z, temperature), expected_xent)
    expected_logistic = math.log(1 + math.exp(-1 / temperature)) + math.log(2)  # -log sig(5) - log sig(0)
    check("nt_logistic known value", nt_logistic_loss(z, z, temperature), expected_logistic)
    check("triplet m=0.5 is satisfied, loss 0", triplet_loss(z, z, 0.5), 0.0)
    check("triplet m=1.5 violated by 0.5", triplet_loss(z, z, 1.5), 0.5)


def test_semi_hard_window():
    """Negatives at s = 0.9 (too hard), 0.7 and 0.5 (semi-hard for window 0.4), 0.0 (easy), positive s = 1."""
    similarity = torch.tensor([[1.0, 0.9, 0.7, 0.5, 0.0]])
    positive_similarity = torch.tensor([1.0])
    negative_mask = torch.tensor([[False, True, True, True, True]])  # column 0 plays the role of the positive
    mask = semi_hard_mask(similarity, positive_similarity, negative_mask, window=0.4)
    assert mask.tolist() == [[False, True, True, False, False]], mask  # 0.9 and 0.7 lie in (0.6, 1.0)
    print("ok  semi_hard_mask window")


def test_empty_semi_hard_set_is_finite():
    """Identical orthogonal views and a tiny window: no negative lies in (1 - 0.05, 1), so the set is empty."""
    z = torch.eye(4)
    triplet = triplet_loss(z, z, 0.05, semi_hard=True)
    logistic = nt_logistic_loss(z, z, 0.2, semi_hard=True)
    assert triplet.item() == 0.0, triplet
    check("empty set: logistic keeps only the positive term", logistic, math.log(1 + math.exp(-1 / 0.2)))


def test_symmetry_and_positive_pulls_loss_down():
    z1, z2 = random_views(seed=1)
    check("nt_xent symmetric in the two views", nt_xent_loss(z1, z2, 0.2), nt_xent_loss(z2, z1, 0.2))
    aligned = z1 + 0.01 * torch.randn_like(z1)
    assert nt_xent_loss(z1, aligned, 0.2) < nt_xent_loss(z1, z2, 0.2), "closer positives must lower the loss"
    print("ok  closer positives lower nt_xent")


def test_numerical_stability():
    """Low temperature, huge vectors and half-precision input: finite loss and finite gradient."""
    torch.manual_seed(0)
    for scale in (1.0, 1e4):
        z1 = (torch.randn(32, 128) * scale).half().requires_grad_(False)
        z2 = (torch.randn(32, 128) * scale).half()
        for name, loss_fn in (("nt_xent", lambda a, b: nt_xent_loss(a, b, 0.01)),
                              ("nt_logistic", lambda a, b: nt_logistic_loss(a, b, 0.01)),
                              ("triplet", lambda a, b: triplet_loss(a, b, 0.5, True))):
            a = z1.float().requires_grad_(True)
            loss = loss_fn(a, z2.float())
            loss.backward()
            assert torch.isfinite(loss) and torch.isfinite(a.grad).all(), f"{name} scale={scale}"
        # half-precision tensors straight in: losses.py casts to float32 itself
        assert torch.isfinite(nt_xent_loss(z1, z2, 0.01)), f"half input scale={scale}"
    print("ok  finite loss and gradient at tau = 0.01 for tiny and huge vectors, half input")


def test_dispatcher_by_name():
    """The config carries a loss name, and contrastive_loss must route it to the right function."""
    z1, z2 = random_views(seed=5)
    check("dispatch nt_xent", contrastive_loss("nt_xent", z1, z2, temperature=0.3), nt_xent_loss(z1, z2, 0.3))
    check("dispatch nt_logistic semi-hard", contrastive_loss("nt_logistic", z1, z2, temperature=0.3, semi_hard=True),
          nt_logistic_loss(z1, z2, 0.3, True))
    check("dispatch triplet", contrastive_loss("triplet", z1, z2, margin=0.4, semi_hard=True), triplet_loss(z1, z2, 0.4, True))
    try:
        contrastive_loss("margin_triplet", z1, z2)
    except ValueError:
        print("ok  unknown loss name is rejected")
    else:
        raise AssertionError("an unknown loss name must raise")


def test_similarity_shapes_and_masks():
    z1, z2 = random_views(n=5)
    similarity, positive_index, negative_mask = pair_similarities(z1, z2)
    assert similarity.shape == (10, 10) and negative_mask.sum(dim=1).eq(8).all()  # 2N - 2 negatives each
    assert positive_index.tolist() == [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
    assert not negative_mask.diagonal().any() and not negative_mask[torch.arange(10), positive_index].any()
    try:
        nt_xent_loss(z1[:1], z2[:1], 0.2)
    except ValueError:
        print("ok  masks, positive index, and a batch of one is rejected")
    else:
        raise AssertionError("a batch of one image must be rejected")


if __name__ == "__main__":
    for test in (test_against_handout_formulas, test_against_handout_formulas_on_hard_views,
                 test_known_values_for_identical_orthogonal_views, test_semi_hard_window,
                 test_empty_semi_hard_set_is_finite, test_symmetry_and_positive_pulls_loss_down,
                 test_numerical_stability, test_dispatcher_by_name, test_similarity_shapes_and_masks):
        print(f"\n== {test.__name__}")
        test()
    print("\nALL LOSS TESTS PASSED")
