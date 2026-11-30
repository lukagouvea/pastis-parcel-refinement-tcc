"""Post-hoc AP50/AR50 by area, with historical independent object filters."""
import numpy as np
from scipy import ndimage
from .metrics import object_ap_ar


SCALES = {'all': (1, None), 'small': (1, 1024), 'medium': (1025, 9216)}


def ap_ar_by_size(prediction, target, probability):
    prediction, target, probability = map(np.asarray, (prediction, target, probability))
    if target.ndim != 2 or prediction.shape != target.shape or probability.shape != target.shape:
        raise ValueError('Aligned 2D prediction, target and crop probability required')
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError('Crop probability must be finite and within [0,1]')
    valid = target != 19
    if not valid.any():
        return {scale: dict(ap50=None, ar50=None, n_pred=0, n_gt=0, evaluable=False) for scale in SCALES}
    pred = (prediction == 1) & valid
    truth = (target == 1) & valid
    structure = np.ones((3, 3), dtype=bool)
    labels_pred, _ = ndimage.label(pred, structure)
    labels_gt, _ = ndimage.label(truth, structure)
    pred_areas = np.bincount(labels_pred.ravel())
    gt_areas = np.bincount(labels_gt.ravel())
    result = {}
    for scale, (lower, upper) in SCALES.items():
        def keep(areas, labels):
            selected = areas >= lower
            if upper is not None:
                selected &= areas <= upper
            selected[0] = False
            return selected[labels]
        filtered_pred = keep(pred_areas, labels_pred)
        filtered_gt = keep(gt_areas, labels_gt)
        ap, ar, n_pred, n_gt = object_ap_ar(filtered_pred, filtered_gt, probability)
        result[scale] = dict(ap50=ap, ar50=ar, n_pred=n_pred, n_gt=n_gt, evaluable=True)
    return result
