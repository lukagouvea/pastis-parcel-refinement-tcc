"""Historical binary definitions: GTC 4-connectivity; AP50/AR50 8-connectivity."""
import numpy as np
from scipy import ndimage


def components(pred, truth, connectivity):
    structure = ndimage.generate_binary_structure(2, connectivity)
    p, npred = ndimage.label(pred, structure)
    g, ngt = ndimage.label(truth, structure)
    pa = np.bincount(p.ravel(), minlength=npred + 1)
    ga = np.bincount(g.ravel(), minlength=ngt + 1)
    both = (p > 0) & (g > 0)
    pairs, intersections = np.unique(p[both].astype(np.int64) * (ngt + 1) + g[both], return_counts=True)
    return p, g, pa, ga, pairs // (ngt + 1), pairs % (ngt + 1), intersections


def object_gtc(pred, truth):
    p, g, pa, ga, ps, gs, overlap = components(pred, truth, 1)
    if len(pa) == 1:
        return float(len(ga) > 1)
    best = np.zeros(len(pa), dtype=np.int64)
    matched_area = np.zeros(len(pa), dtype=np.int64)
    # np.unique sorts pairs, so equal overlaps keep the lowest GT label,
    # matching the historical bincount(...).argmax().
    for pid, gid, count in zip(ps, gs, overlap):
        if count > best[pid]:
            best[pid], matched_area[pid] = count, ga[gid]
    oc = 1 - best[1:] / np.maximum(matched_area[1:], 1)
    uc = 1 - best[1:] / pa[1:]
    return float(np.sum(pa[1:] * np.sqrt((oc ** 2 + uc ** 2) / 2)) / pa[1:].sum())


def object_ap_ar(pred, truth, probability):
    p, g, pa, ga, ps, gs, overlap = components(pred, truth, 2)
    npred, ngt = len(pa) - 1, len(ga) - 1
    if not npred or not ngt:
        return 0., 0., npred, ngt
    scores = np.bincount(p.ravel(), weights=np.asarray(probability).ravel(), minlength=len(pa))[1:] / pa[1:]
    order = np.argsort(-scores, kind='stable')
    matched = np.zeros(npred, dtype=bool)
    iou = overlap / (pa[ps] + ga[gs] - overlap)
    # Strict IoU > .5 makes matches unique on disjoint component masks.
    matched[ps[iou > .5] - 1] = True
    tp = np.cumsum(matched[order])
    recall = tp / ngt
    precision = tp / np.arange(1, npred + 1)
    r = np.r_[0., recall, 1.]
    pr = np.r_[0., precision, 0.]
    pr = np.maximum.accumulate(pr[::-1])[::-1]
    changed = np.flatnonzero(r[1:] != r[:-1])
    ap = np.sum((r[changed + 1] - r[changed]) * pr[changed + 1])
    return float(ap), float(recall[-1]), npred, ngt


class BinaryMetrics:
    def __init__(self):
        self.tp = self.fp = self.fn = self.valid = self.patches = 0
        self.area = self.gtc_weighted = self.ap_sum = self.ar_sum = 0.
        self.target_objects4 = self.pred_objects8 = self.gt_objects8 = 0

    def update(self, prediction, target, probability):
        prediction, target = np.asarray(prediction), np.asarray(target)
        valid = target != 19
        if not valid.any():
            return
        pred, truth = (prediction == 1) & valid, (target == 1) & valid
        self.tp += int((pred & truth).sum())
        self.fp += int((pred & ~truth).sum())
        self.fn += int((~pred & truth).sum())
        self.valid += int(valid.sum())
        self.patches += 1
        area = int(pred.sum())
        self.gtc_weighted += area * object_gtc(pred, truth)
        self.area += area
        self.target_objects4 += ndimage.label(truth)[1]
        ap, ar, npred, ngt = object_ap_ar(pred, truth, probability)
        self.ap_sum += ap
        self.ar_sum += ar
        self.pred_objects8 += npred
        self.gt_objects8 += ngt

    def compute(self):
        if not self.patches:
            return {**{k: None for k in ('iou', 'precision', 'recall', 'gtc', 'ap', 'ar')}, 'patches': 0, 'valid_pixels': 0}
        return dict(iou=self.tp / max(self.tp + self.fp + self.fn, 1),
                    precision=self.tp / max(self.tp + self.fp, 1),
                    recall=self.tp / max(self.tp + self.fn, 1),
                    gtc=self.gtc_weighted / self.area if self.area else float(self.target_objects4 > 0),
                    ap=self.ap_sum / self.patches, ar=self.ar_sum / self.patches,
                    patches=self.patches, valid_pixels=self.valid,
                    tp=self.tp, fp=self.fp, fn=self.fn,
                    gtc_weighted=self.gtc_weighted, prediction_area=self.area,
                    target_objects4=self.target_objects4,
                    ap_sum=self.ap_sum, ar_sum=self.ar_sum,
                    predicted_objects8=self.pred_objects8, target_objects8=self.gt_objects8)
