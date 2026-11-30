"""The campaign's four binary metrics, with vectorized component matching."""
import numpy as np
from scipy import ndimage


def object_error(prediction, target):
    predicted, count = ndimage.label(prediction)
    truth, truth_count = ndimage.label(target)
    if not count:
        return float(truth_count > 0), 0, int(truth_count), 0
    area = np.bincount(predicted.ravel(), minlength=count + 1)[1:].astype(float)
    truth_area = np.bincount(truth.ravel(), minlength=truth_count + 1)
    overlap = (predicted > 0) & (truth > 0)
    encoded = predicted[overlap].astype(np.int64) * (truth_count + 1) + truth[overlap]
    pairs, counts = np.unique(encoded, return_counts=True)
    p, g = pairs // (truth_count + 1), pairs % (truth_count + 1)
    intersection, matched_area = np.zeros(count), np.zeros(count)
    if len(p):
        # Same tie handling as np.bincount(overlaps).argmax(): lowest GT label.
        order = np.lexsort((g, -counts, p))
        groups = p[order]
        first = np.r_[True, groups[1:] != groups[:-1]]
        selected = order[first]
        intersection[p[selected] - 1] = counts[selected]
        matched_area[p[selected] - 1] = truth_area[g[selected]]
    oc = 1 - intersection / np.maximum(matched_area, 1)
    uc = 1 - intersection / area
    tc = np.sqrt((oc * oc + uc * uc) / 2)
    total_area = int(prediction.sum())
    return float(np.sum(area * tc) / total_area), int(count), int(truth_count), total_area


class FourMetricsMeter:
    def __init__(self):
        self.stats = {name: {'tp': 0, 'fp': 0, 'fn': 0, 'gtc_sum': 0., 'area': 0, 'objects': 0, 'target_objects': 0}
                      for name in ('coarse', 'refined')}
        self.patches, self.pixels = 0, 0

    def update(self, coarse, refined, target, valid):
        def array(value):
            return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)
        coarse, refined, target, valid = map(array, (coarse, refined, target, valid))
        for c, r, t, v in zip(coarse, refined, target, valid):
            v = np.squeeze(v).astype(bool)
            t = (np.squeeze(t) > .5) & v
            for name, pred in (('coarse', np.squeeze(c) > 0), ('refined', np.squeeze(r) > .5)):
                pred = pred & v
                s = self.stats[name]
                s['tp'] += int((pred & t).sum())
                s['fp'] += int((pred & ~t).sum())
                s['fn'] += int((~pred & t).sum())
                gtc, objects, targets, area = object_error(pred, t)
                s['gtc_sum'] += area * gtc
                s['area'] += area
                s['objects'] += objects
                s['target_objects'] += targets
            self.pixels += int(v.sum())
            self.patches += 1

    def merge(self, other):
        for name in self.stats:
            for key in self.stats[name]:
                self.stats[name][key] += other.stats[name][key]
        self.pixels += other.pixels
        self.patches += other.patches

    def compute(self):
        result = {'evaluated_pixels': self.pixels, 'candidate_patches': self.patches}
        for name, s in self.stats.items():
            result.update({f'{name}_iou': s['tp'] / max(s['tp'] + s['fp'] + s['fn'], 1),
                           f'{name}_precision': s['tp'] / max(s['tp'] + s['fp'], 1),
                           f'{name}_recall': s['tp'] / max(s['tp'] + s['fn'], 1),
                           f'{name}_gtc': s['gtc_sum'] / s['area'] if s['area'] else float(s['target_objects'] > 0),
                           f'{name}_objects': s['objects']})
        for key in ('iou', 'recall', 'precision'):
            result[f'{key}_gain'] = result[f'refined_{key}'] - result[f'coarse_{key}']
        result['gtc_reduction'] = result['coarse_gtc'] - result['refined_gtc']
        return result
