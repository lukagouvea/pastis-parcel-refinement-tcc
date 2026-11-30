"""Change object ranking while keeping the SegRefiner mask fixed."""
from __future__ import annotations

import numpy as np

from parcel_hrnet.size_metrics import SCALES, ap_ar_by_size


def _alphas(values):
    values = list(values)
    if (not values or any(not np.isfinite(a) or not 0 <= a <= 1 for a in values)
            or values != sorted(set(values)) or values[0] != 0 or values[-1] != 1):
        raise ValueError('Distinct increasing finite alphas in [0,1], including 0 and 1, required')
    return values


def validate_score_config(rows, alphas):
    _alphas(alphas)
    if not rows or any(row['fold'] != 4 for row in rows):
        raise ValueError('Only the complete geographic validation fold 4 is allowed')
    if len({row['patch_id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate validation patch')


def compare_patch(coarse, refined, target, coarse_probability, refined_probability, alphas):
    """Scores are averaged inside fixed 8-connected objects by the existing metric.

    Alpha is the HRNet contribution. The mixed probability never defines a mask.
    """
    alphas = _alphas(alphas)
    coarse, refined, target, cp, rp = map(np.asarray, (coarse, refined, target, coarse_probability, refined_probability))
    if target.ndim != 2 or any(value.shape != target.shape for value in (coarse, refined, cp, rp)):
        raise ValueError('Aligned 2D masks, targets and probabilities required')
    if not np.isin(coarse, [0, 1]).all() or not np.isin(refined, [0, 1]).all() or not np.isin(target, [0, 1, 2, 19]).all():
        raise ValueError('Invalid binary mask or encoded target')
    for value in (cp, rp):
        if not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
            raise ValueError('Finite probabilities in [0,1] required')
    result = dict(coarse=ap_ar_by_size(coarse, target, cp), variants={})
    for alpha in alphas:
        # Float64 preserves ordering for near ties; endpoints reproduce each source.
        probability = alpha * cp.astype(np.float64) + (1-alpha) * rp.astype(np.float64)
        result['variants'][f'{alpha:g}'] = ap_ar_by_size(refined, target, probability)
    return result


def summarize_comparison(rows, alphas, bootstrap_repetitions=2000, seed=42):
    """Historical patch-macro AP and paired, exploratory patch bootstrap."""
    alphas = _alphas(alphas)
    if type(bootstrap_repetitions) is not int or bootstrap_repetitions < 1:
        raise ValueError('Positive integer bootstrap repetitions required')
    evaluable = [row for row in rows if row['coarse']['all']['evaluable']]
    if not evaluable:
        raise ValueError('No valid validation pixels')
    def average(source):
        return {scale:{key:float(np.mean([source(row)[scale][key] for row in evaluable]))
                       for key in ('ap50', 'ar50')} for scale in SCALES}
    baseline = average(lambda row:row['coarse'])
    variants = {f'{a:g}':average(lambda row:row['variants'][f'{a:g}']) for a in alphas}
    for scale in SCALES:
        recalls = [variant[scale]['ar50'] for variant in variants.values()]
        if not np.allclose(recalls, recalls[0], rtol=0, atol=1e-12):
            raise ValueError('AR changed despite a fixed refined mask')
    indices = np.random.default_rng(seed).integers(len(evaluable), size=(bootstrap_repetitions, len(evaluable)))
    coarse_ap = np.array([row['coarse']['all']['ap50'] for row in evaluable])
    own_ap = np.array([row['variants']['0']['all']['ap50'] for row in evaluable])
    for alpha, variant in variants.items():
        values = np.array([row['variants'][alpha]['all']['ap50'] for row in evaluable])
        for label, reference in [('coarse', coarse_ap), ('refined_own_scores', own_ap)]:
            differences = values-reference
            limits = np.quantile(differences[indices].mean(1), [.025, .975])
            variant[f'delta_vs_{label}'] = dict(mean=float(differences.mean()), ci95=limits.tolist())
    selected = max(alphas, key=lambda a:(variants[f'{a:g}']['all']['ap50'], a))
    return dict(patches=len(evaluable), total_patches=len(rows), coarse=baseline, variants=variants,
                selected_alpha=float(selected), selection='Highest validation AP50; exact ties prefer larger HRNet weight',
                bootstrap=dict(repetitions=bootstrap_repetitions, seed=seed, unit='paired patch',
                               limitation='Exploratory; does not account for all spatial dependence or selection among alphas'))
