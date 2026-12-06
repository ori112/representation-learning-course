"""Contrastive losses for SimCLR: NT-Xent, NT-Logistic and the margin triplet loss.

The function names follow lec4/losses.py (nt_xent_loss, triplet_loss), with nt_logistic_loss added.

All three take the projection-head outputs of two views of the same N images: z1[i] and z2[i]
are the two views of image i. The 2N views are stacked, so every view has one positive (the
other view of its image) and 2N - 2 negatives (every view of every other image). The loss is
averaged over all 2N anchors, which is the 1 / (2N) sum of the handout.

The losses differ only in how they use the cosine similarities s_ik:
  NT-Xent       softmax over all other views, so hard negatives (large s_ik) dominate by themselves
  NT-Logistic   a separate logistic term per pair, every negative is weighted the same
  margin triplet  a hinge per negative, zero once the positive beats the negative by the margin

NT-Logistic and the triplet loss can use semi-hard negatives only (see semi_hard_mask).
"""
import torch
import torch.nn.functional as F

# NT-Logistic has no margin of its own, so its semi-hard window is a fixed cosine gap.
# The triplet loss uses its own margin as the window, as in FaceNet.
SEMI_HARD_WINDOW = 0.2


def pair_similarities(z1, z2):
    """Cosine similarities of all 2N views, plus which entries are positives and negatives.

    Returns:
        similarity      [2N, 2N], s_ik
        positive_index  [2N], the row of the positive of each view (view i and view i + N pair up)
        negative_mask   [2N, 2N], True where k is a negative of anchor i (not itself, not its positive)

    Everything is computed in float32 even under 16-bit mixed precision. At a temperature of 0.05
    the logits reach 20 and exp(20) is far outside half precision, so a half-precision loss would
    overflow. The cast is cheap because z has only 128 dimensions.
    """
    if z1.shape != z2.shape or z1.shape[0] < 2:
        raise ValueError("z1 and z2 need the same shape and at least two images")
    batch_size = z1.shape[0]
    with torch.autocast(device_type=z1.device.type, enabled=False):
        views = F.normalize(torch.cat([z1, z2], dim=0).float(), dim=1)  # [2N, D], unit length
        similarity = views @ views.T  # [2N, 2N]
    anchors = torch.arange(2 * batch_size, device=z1.device)
    positive_index = (anchors + batch_size) % (2 * batch_size)
    negative_mask = torch.ones_like(similarity, dtype=torch.bool)
    negative_mask[anchors, anchors] = False  # a view is not its own negative
    negative_mask[anchors, positive_index] = False  # and its positive is not a negative
    return similarity, positive_index, negative_mask


def semi_hard_mask(similarity, positive_similarity, negative_mask, window):
    """Keep the negatives with s_ip - window < s_ik < s_ip.

    These are harder than the easy negatives (which are far below the positive and give no
    signal) but not harder than the positive itself (which are often false negatives or noise).
    In distance terms this is d(a, p) < d(a, n) < d(a, p) + margin, the FaceNet definition.
    """
    positive_similarity = positive_similarity.unsqueeze(1)  # [2N, 1]
    in_window = (similarity < positive_similarity) & (similarity > positive_similarity - window)
    return negative_mask & in_window


def nt_xent_loss(z1, z2, temperature):
    """NT-Xent: l_ij = -log( exp(s_ij / T) / sum over k != i of exp(s_ik / T) ).

    The positive stays in the denominator, as in the handout. Written as a cross entropy over a
    row of logits, which PyTorch evaluates with the log-sum-exp trick, so it cannot overflow.
    """
    similarity, positive_index, _ = pair_similarities(z1, z2)
    logits = similarity / temperature
    own_view = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(own_view, float("-inf"))  # drop k = i from the sum
    return F.cross_entropy(logits, positive_index)


def nt_logistic_loss(z1, z2, temperature, semi_hard=False, window=SEMI_HARD_WINDOW):
    """NT-Logistic: L_i = -log sigmoid(s_ip / T) - mean over negatives of log sigmoid(-s_ik / T).

    logsigmoid is the stable form of log(sigmoid(x)). With semi_hard the mean runs over the
    semi-hard negatives only, and an anchor with none keeps just its positive term.
    """
    similarity, positive_index, negative_mask = pair_similarities(z1, z2)
    positive_similarity = similarity.gather(1, positive_index.unsqueeze(1)).squeeze(1)
    if semi_hard:
        negative_mask = semi_hard_mask(similarity, positive_similarity, negative_mask, window)
    positive_term = -F.logsigmoid(positive_similarity / temperature)
    negative_terms = -F.logsigmoid(-similarity / temperature)
    negative_count = negative_mask.sum(dim=1).clamp(min=1)  # clamp: an empty set gives 0 / 1 = 0
    negative_term = (negative_terms * negative_mask).sum(dim=1) / negative_count
    return (positive_term + negative_term).mean()


def triplet_loss(z1, z2, margin, semi_hard=False):
    """Margin triplet: L_i = mean over negatives of max(0, s_ik - s_ip + m).

    The hinge is zero once the positive is more similar than the negative by the margin, so
    easy negatives add nothing. With semi_hard the mean runs over the negatives inside the
    margin window only, and an anchor with none contributes zero.
    """
    similarity, positive_index, negative_mask = pair_similarities(z1, z2)
    positive_similarity = similarity.gather(1, positive_index.unsqueeze(1)).squeeze(1)
    if semi_hard:
        negative_mask = semi_hard_mask(similarity, positive_similarity, negative_mask, window=margin)
    violation = F.relu(similarity - positive_similarity.unsqueeze(1) + margin)
    negative_count = negative_mask.sum(dim=1).clamp(min=1)
    return ((violation * negative_mask).sum(dim=1) / negative_count).mean()


def contrastive_loss(name, z1, z2, temperature=0.2, margin=0.5, semi_hard=False):
    """Pick a loss by name, so the SimCLR module and the config only carry a string."""
    if name == "nt_xent":
        return nt_xent_loss(z1, z2, temperature)
    if name == "nt_logistic":
        return nt_logistic_loss(z1, z2, temperature, semi_hard)
    if name == "triplet":
        return triplet_loss(z1, z2, margin, semi_hard)
    raise ValueError(f"Unknown loss {name!r}. Use 'nt_xent', 'nt_logistic' or 'triplet'.")
