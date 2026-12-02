"""Shared ESCI experiment metrics and online cutoff-aware LambdaRank loss."""
import numpy as np
import torch
import torch.nn.functional as F

from .listwise import measure
from .metrics import ndcg


def lambda_loss(scores, gains, cutoff=10):
    # Input ties retain product_id order. Pair weights are detached from autograd.
    scores = scores.float()
    with torch.no_grad():
        weights = gains.float().exp2() - 1
        order = scores.detach().argsort(descending=True, stable=True)
        positions = torch.arange(len(scores), device=scores.device)
        discount = torch.where(positions < cutoff, (positions + 2).float().log2().reciprocal(), 0.)
        idcg = (weights.sort(descending=True).values * discount).sum()
        current = torch.empty_like(discount).scatter_(0, order, discount)
        delta = (weights[:, None] - weights).clamp_min(0) * (current[:, None] - current).abs()
        delta = delta / idcg.clamp_min(1e-12)
    return (delta * F.softplus(scores[None, :] - scores[:, None])).sum() / delta.sum().clamp_min(1e-12)


def evaluate_rank(frame, predictions):
    metrics, per = measure(frame, predictions)
    joined = frame.merge(predictions, on="example_id", validate="one_to_one")
    rates = []
    linear, exponential = [], []
    for _, group in joined.groupby("query_id", sort=False):
        scores = group.score.to_numpy()
        gains = group.gain.to_numpy(dtype=float)
        linear.append(ndcg(gains, scores, group.product_id, len(group)))
        exponential.append(ndcg(np.exp2(gains)-1, scores, group.product_id, len(group)))
        ordered = group.sort_values(["score", "product_id"], ascending=[False, True]).esci_label
        positives = ordered.eq("E")
        negatives = ordered.eq("S")
        count = positives.sum() * negatives.sum()
        if count:
            rates.append(float(negatives.cumsum()[positives].sum() / count))
    metrics.update(full_ndcg_linear=float(np.mean(linear)), full_ndcg_exponential=float(np.mean(exponential)),
                   substitute_above_exact_rate=float(np.mean(rates)) if rates else None,
                   substitute_exact_eligible_queries=len(rates))
    return metrics, per

