import numpy as np
import torch

from skimage import measure


def compute_ap_ar(out, prd, lab, iou_thresholds=[0.5], scale='all', print_bool=False):

    epsilon = 1e-8

    prd_ins = measure.label(prd)
    lab_ins = measure.label(lab)
    
    # Parcel sizes for S2.
    all_lim = 1 #5 * 5
    small_lim = 32 * 32
    large_lim = 96 * 96

    lab_flat = lab_ins.ravel()
    prd_flat = prd_ins.ravel()
    out_flat = out.ravel()

    # Áreas de todas as instâncias (antes dos filtros). O índice 0 é o fundo.
    area_gt_all   = np.bincount(lab_flat)
    area_pred_all = np.bincount(prd_flat)

    # Filtro por área mínima + escala, aplicado de uma vez sobre a tabela de áreas
    # (em vez de varrer a imagem inteira uma vez por região).
    def keep_table(area):
        keep = area >= all_lim
        if scale == 'small':
            keep &= area <= small_lim
        elif scale == 'medium':
            keep &= (area > small_lim) & (area <= large_lim)
        elif scale == 'large':
            keep &= area > large_lim
        keep[0] = False
        return keep

    kept_gt   = np.flatnonzero(keep_table(area_gt_all))
    kept_pred = np.flatnonzero(keep_table(area_pred_all))

    n_gt   = len(kept_gt)
    n_pred = len(kept_pred)

    # Mapas "label original -> novo label consecutivo" (0 = removido). A numeração
    # consecutiva em ordem crescente é a mesma que measure.label(new_*) produziria.
    gt_map = np.zeros(len(area_gt_all), dtype=np.int64)
    gt_map[kept_gt] = np.arange(1, n_gt + 1)
    pred_map = np.zeros(len(area_pred_all), dtype=np.int64)
    pred_map[kept_pred] = np.arange(1, n_pred + 1)

    area_gt   = area_gt_all[kept_gt]       # índice = novo label - 1
    area_pred = area_pred_all[kept_pred]   # índice = novo label - 1

    # Score médio de cada predição.
    sums   = np.bincount(prd_flat, weights=out_flat, minlength=len(area_pred_all))
    scores = sums[kept_pred] / (area_pred + epsilon)

    # Interseções GT x predição (só nos pixels onde ambos existem).
    mask = (lab_flat > 0) & (prd_flat > 0)
    gt   = gt_map[lab_flat[mask]]
    pred = pred_map[prd_flat[mask]]
    valid = (gt > 0) & (pred > 0)
    gt   = gt[valid]
    pred = pred[valid]

    max_gt = n_gt + 1
    pairs  = pred * max_gt + gt

    if pairs.size == 0:
        nz            = np.zeros(0, dtype=np.int64)
        intersections = np.zeros(0, dtype=np.int64)
    elif (n_pred + 1) * max_gt <= 8 * pairs.size + 65536:
        inter = np.bincount(pairs)
        nz            = np.nonzero(inter)[0]
        intersections = inter[nz]
    else:
        # Espaço de pares muito esparso: evita alocar um bincount gigante.
        nz, intersections = np.unique(pairs, return_counts=True)

    pred_ids = nz // max_gt
    gt_ids   = nz % max_gt

    ious = intersections / (
        area_pred[pred_ids - 1] + area_gt[gt_ids - 1] - intersections + epsilon
    )

    # Ordem de avaliação: score decrescente, empates na ordem crescente do label
    # (equivalente ao sort estável com reverse=True da versão original).
    if np.isnan(scores).any():
        pred_scores = [(p, scores[p - 1]) for p in range(1, n_pred + 1)]
        pred_scores.sort(key=lambda x: x[1], reverse=True)
        order = np.array([p for p, _ in pred_scores], dtype=np.int64)
    else:
        order = np.argsort(-scores, kind='stable') + 1

    rank = np.empty(n_pred + 1, dtype=np.int64)   # label -> posição na ordem de score
    rank[order] = np.arange(n_pred)

    total_true = n_gt

    aps = []
    ars = []

    for thr in iou_thresholds:

        sel = (ious > thr) & (ious > 0.0)

        tp_np = np.zeros(n_pred, dtype=bool)

        if thr >= 0.5:
            # Com IoU > 0.5 cada predição só pode casar com um GT e vice-versa, então
            # o conjunto "used" nunca bloqueia nada e o match é direto.
            tp_np[rank[pred_ids[sel]]] = True
        else:
            # Caso geral: guloso em ordem de score, melhor GT ainda não usado.
            ps = pred_ids[sel]
            gs = gt_ids[sel].tolist()
            vs = ious[sel].tolist()

            if ps.size:
                starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
                ends   = np.r_[starts[1:], ps.size]
                cand_p = ps[starts]
                cand_order = np.argsort(rank[cand_p], kind='stable')
                starts = starts[cand_order].tolist()
                ends   = ends[cand_order].tolist()
                cand_r = rank[cand_p][cand_order].tolist()

                used = set()
                for s, e, r in zip(starts, ends, cand_r):
                    best_iou_val = 0.0
                    best_gt_id   = None
                    for k in range(s, e):
                        iou_val = vs[k]
                        g       = gs[k]
                        if iou_val > best_iou_val and g not in used:
                            best_iou_val = iou_val
                            best_gt_id   = g
                    if best_gt_id is not None:
                        tp_np[r] = True
                        used.add(best_gt_id)

        tp = torch.from_numpy(tp_np.astype(np.float32))
        fp = torch.from_numpy((~tp_np).astype(np.float32))

        tp_cum = torch.cumsum(tp, dim=0)
        fp_cum = torch.cumsum(fp, dim=0)

        recalls    = tp_cum / (total_true + epsilon)
        precisions = tp_cum / (tp_cum + fp_cum + epsilon)

        recalls    = torch.cat((torch.tensor([0.0]), recalls,    torch.tensor([1.0])))
        precisions = torch.cat((torch.tensor([0.0]), precisions, torch.tensor([0.0])))

        # Máximo acumulado de trás para frente (substitui o loop em Python).
        precisions = torch.cummax(precisions.flip(0), dim=0).values.flip(0)

        idx = torch.where(recalls[1:] != recalls[:-1])[0]
        ap  = torch.sum((recalls[idx + 1] - recalls[idx]) * precisions[idx + 1])
        aps.append(ap)

        ars.append(recalls[-2].item())

    return aps, ars
