"""Representation diagnostics for contrastive learning: alignment, uniformity, per-dimension std,
effective rank. Pure functions on embeddings, so each can be tested against a known answer.

A contrastive loss can fail quietly: if every image maps to nearly the same point (complete
collapse) or the points fill only a few directions (dimensional collapse), the loss can still look
fine while the representation is useless. These four numbers make that visible.

  alignment      mean squared distance between the two views of an image (low = views agree)
  uniformity     log of the mean Gaussian kernel between different images (low = spread out)
  dimension std  std of every embedding coordinate across images (near 1/sqrt(d) = spread, 0 = collapse)
  effective rank how many directions the embeddings really use (d = all, 1 = one line)

Alignment and uniformity are from Wang and Isola (2020). Both act on unit-length embeddings z-hat.
"""
import torch
import torch.nn.functional as F


def normalize(z):
    """Unit-length float32 rows. The diagnostics are defined on the unit sphere."""
    return F.normalize(z.detach().float(), dim=1)


def alignment(z1, z2):
    """E || z-hat_1 - z-hat_2 ||^2 over positive pairs (alpha = 2). 0 = identical views, 2 = unrelated, 4 = opposite."""
    return (normalize(z1) - normalize(z2)).pow(2).sum(dim=1).mean()


def uniformity(z, t=2.0, max_points=4096):
    """log E exp(-t || z-hat_i - z-hat_j ||^2) over pairs of different embeddings (t = 2).

    For points spread evenly on a sphere it is -4 + 8 / d (-3.94 at d = 128, -4 in the limit), and 0 when all points coincide.
    The all-pairs matrix grows with the square of the number of points, so a deterministic,
    evenly spaced subset of at most max_points is used (4096 points = 8.4 million pairs).
    """
    z = normalize(z)
    if z.shape[0] > max_points:
        z = z[torch.linspace(0, z.shape[0] - 1, max_points).long()]
    squared_distance = torch.pdist(z, p=2).pow(2)  # every pair once, never a point with itself
    return squared_distance.mul(-t).exp().mean().log()


def dimension_std(z):
    """Std of each coordinate of z-hat across images: a [d] tensor.

    For points spread evenly on the unit sphere every coordinate has std 1 / sqrt(d). Coordinates
    near 0 mean those directions carry no information, and all near 0 is complete collapse.
    """
    return normalize(z).std(dim=0)


def effective_rank(features):
    """exp of the entropy of the normalized singular values of the centered features (Roy and Vetterli).

    Equals d when all d directions are used equally and 1 when the features lie on a line, so it
    detects dimensional collapse that a healthy-looking loss can hide. Not normalized to unit length:
    the representation h is judged as it is.
    """
    centered = features.detach().double()
    centered = centered - centered.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered)
    weights = singular_values / singular_values.sum().clamp(min=1e-12)
    entropy = -(weights * torch.log(weights.clamp(min=1e-12))).sum()
    return torch.exp(entropy).float()


def collapse_report(z1, z2, h):
    """All diagnostics of one validation pass as a flat dict of floats, ready for logging.

    z1, z2: projection-head outputs of the two views, [N, D]. h: the encoder output of view 1, [N, H].
    """
    z_all = torch.cat([z1, z2])
    std = dimension_std(z_all)
    reference = 1.0 / (z1.shape[1] ** 0.5)
    return {
        "alignment": alignment(z1, z2).item(),
        "uniformity": uniformity(z_all).item(),
        "dim_std_mean": std.mean().item(),
        "dim_std_min": std.min().item(),
        "dim_std_reference": reference,
        "effective_rank_z": effective_rank(z_all).item(),
        "effective_rank_h": effective_rank(h).item(),
    }
