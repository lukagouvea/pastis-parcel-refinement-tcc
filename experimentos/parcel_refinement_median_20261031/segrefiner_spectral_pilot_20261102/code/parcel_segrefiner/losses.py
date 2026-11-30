"""Optional region-overlap objective for the short SegRefiner pilot.

Tanimoto with complement, Diakogiannis et al. (2020), equations 3–4:
https://arxiv.org/html/1904.00592v3
This is a loss ablation, not the multitask ResUNet-a architecture.
"""
import math

import torch

from .legacy_optimization import DenoisingLoss


def masked_tanimoto_loss(logits, target, valid):
    """Mean 1 - (T(p,y) + T(1-p,1-y))/2 over nonempty valid samples.

    Reduce each sample independently in float32. Mask both complements after
    constructing them so void cannot become background supervision.
    """
    if logits.shape != target.shape or logits.shape != valid.shape or logits.ndim < 2:
        raise ValueError('Logits, targets and validity must have equal batched shapes')
    with torch.autocast(logits.device.type, enabled=False):
        mask = valid.bool()
        p = torch.where(mask, logits.float(), 0.).sigmoid()
        y = torch.where(mask, target.float(), 0.)
        axes = tuple(range(1, logits.ndim))

        def overlap(a, b):
            a = a * mask; b = b * mask
            intersection = (a * b).sum(dim=axes)
            denominator = (a.square() + b.square() - a * b).sum(dim=axes)
            return (intersection + 1e-6) / (denominator + 1e-6)

        per_sample = 1. - .5 * (overlap(p, y) + overlap(1. - p, 1. - y))
        present = mask.flatten(1).any(1)
        return (per_sample * present).sum() / present.sum().clamp_min(1)


class OverlapDenoisingLoss(DenoisingLoss):
    """Original BCE/texture loss plus an explicit Tanimoto coefficient."""
    component_names = ('loss','bce','texture','tanimoto')
    def __init__(self, texture_weight=0., tanimoto_weight=1.):
        if any(not math.isfinite(w) or w < 0 for w in (texture_weight, tanimoto_weight)):
            raise ValueError('Finite nonnegative loss weights required')
        super().__init__(texture_weight)
        self.tanimoto_weight = tanimoto_weight

    def forward(self, logits, target, valid):
        total, components = super().forward(logits, target, valid)
        tanimoto = masked_tanimoto_loss(logits, target, valid)
        if self.tanimoto_weight:
            total = total + self.tanimoto_weight * tanimoto
        components.update(loss=float(total.detach()), tanimoto=float(tanimoto.detach()))
        return total, components
