"""Estatística pareada das validações cruzadas de parcelas (Seção 3.6), protocolo de 25/11/2026.

Entradas: tabelas/parcelas/por_patch.csv (consolidar_por_patch.py) e blocos.csv (blocos_espaciais.py).

1. Ganho por fold. Cada fold agrega suas contagens (agregacao.py) e G_f = sinal × (métrica_A − métrica_B),
   com sinal −1 na GTC, de modo que ganho positivo indica melhora de A em todas as métricas. A estimativa é a
   média não ponderada dos cinco G_f; relatam-se também o DP amostral (ddof 1) e quantos folds têm G_f > 0.
   Os folds descrevem a consistência do ganho; não são tratados como observações independentes.
2. Bootstrap pareado por células espaciais, estratificado por área. Cada uma das quatro áreas Sentinel-2 é
   dividida em células de 25 km (blocos.csv). Em cada réplica e em cada área, sorteiam-se com reposição tantas
   células quantas a área possui; cada patch recebe a multiplicidade de sua célula, qualquer que seja sua
   partição. Assim, patches vizinhos entram juntos mesmo quando pertencem a folds diferentes. O mesmo sorteio
   vale para todos os métodos e origens. Cada réplica recalcula as métricas dos cinco folds com as mesmas regras
   e a média dos G_f. IC95% individual pelos percentis 2,5 e 97,5. Análise exploratória: sem testes de
   hipótese, sem valor-p e sem correção para múltiplas comparações.
3. Contraste de transferência: T = G(NeuroFuser CNN) − [G(HRNet) + G(U-Net 2D)] / 2, por fold e por réplica.

Sensibilidade (sensibilidade_blocos.py): --tamanho-bloco (km; 0 usa o patch como unidade) e --modo:
  area   células com todas as partições, sorteadas dentro de cada área (principal);
  fold   blocos = partição × célula, sorteados dentro de cada fold (protocolo anterior);
  global células com todas as partições, sorteadas sem estratificação.

Saídas em tabelas/parcelas/: metricas_por_fold.csv, comparacoes.csv, transferencia_contraste.csv e
estatistica.json (com --sufixo, os nomes recebem o sufixo e metricas_por_fold.csv não é regravado).
Uso: python3 -I scripts/parcelas/estatistica_pareada.py [--reamostras 10000] [--semente 20261125]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from agregacao import METRICS, TABLES, load, metrics, pixels  # noqa: E402

PRODUCER_ORDER = ['hrnet', 'unet2d', 'sintetica', 'neurofuser_cnn']
KNOWN = ['hrnet', 'unet2d']
TRANSFER = 'neurofuser_cnn'
MAIN = ['cascadepsp', 'segrefiner', 'samrefiner_pp_hf']
REFERENCE = ['segrefiner_pretrain', 'samrefiner_hf_base', 'samrefiner_hf', 'samrefiner_pp_hf_gt']
FOLDS = [1, 2, 3, 4, 5]
SIGN = {'gtc': -1.0}
DEFAULT_BLOCK_KM = 25


MODES = ('area', 'fold', 'global')


def units(size_km, mode):
    """{patch_id: (estrato, unidade)}. Com size_km = 0, cada patch é sua própria unidade."""
    out = {}
    with (TABLES / 'blocos.csv').open() as fh:
        for r in csv.DictReader(fh):
            pid = int(r['patch_id'])
            cell = str(pid) if size_km == 0 else r[f'celula_{size_km}km']
            if mode == 'area':
                out[pid] = (r['tile'], cell)
            elif mode == 'fold':
                out[pid] = (r['particao'], f"{r['particao']}|{cell}")
            elif mode == 'global':
                out[pid] = ('todos', cell)
            else:
                raise ValueError(mode)
    return out


def draw_weights(data, ref_key, size_km, mode, B, rng):
    """{fold: matriz B × n de multiplicidades dos patches} e {estrato: unidades}, compartilhados por todos."""
    lab = units(size_km, mode)
    ids = {f: data[ref_key(f)]['patch_id'] for f in FOLDS}
    present = sorted({lab[int(i)] for f in FOLDS for i in ids[f]})
    strata = sorted({st for st, _ in present})
    column = {}
    blocks = []
    for st in strata:
        names = [u for s2, u in present if s2 == st]
        counts = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=B)
        for k, u in enumerate(names):
            column[(st, u)] = len(blocks)
            blocks.append(counts[:, k])
    blocks = np.stack(blocks, axis=1)
    weights = {f: blocks[:, [column[lab[int(i)]] for i in ids[f]]].astype(float) for f in FOLDS}
    return weights, {st: sum(1 for s2, _ in present if s2 == st) for st in strata}


def run(args):
    data = load()
    producers = [p for p in PRODUCER_ORDER if all(('coarse', p, f) in data for f in FOLDS)]
    available = {(m, p) for (m, p, _) in data if all((m, p, f) in data for f in FOLDS) and p in producers}
    methods = ['coarse'] + [m for m in MAIN + REFERENCE if any((m, p) in available for p in producers)]
    incomplete = sorted({m for (m, _, _) in data} - set(methods))
    for f in FOLDS:
        ids = data[('coarse', producers[0], f)]['patch_id']
        for (m, p) in available:
            if not np.array_equal(data[(m, p, f)]['patch_id'], ids):
                raise ValueError(f'Patches diferentes em {m}/{p}/fold {f}')

    observed = {}
    rows = []
    for (m, p) in sorted(available, key=lambda k: (methods.index(k[0]), producers.index(k[1]))):
        for f in FOLDS:
            block = data[(m, p, f)]
            values = {k: float(v) for k, v in metrics(block).items()}
            ones = {k: float(v[0]) for k, v in metrics(block, np.ones((1, len(block['patch_id'])))).items()}
            if any(abs(values[k] - ones[k]) > 1e-12 for k in values):
                raise AssertionError(f'Pesos unitários não reproduzem {m}/{p}/{f}')
            observed[(m, p, f)] = values
            extra = pixels(block) if m != 'coarse' else {}
            rows.append(dict(method=m, producer=p, fold=f, patches=len(block['patch_id']), **values, **extra))
    if not args.sufixo:
        with open(TABLES / 'metricas_por_fold.csv', 'w', newline='') as fh:
            writer = csv.DictWriter(fh, list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)

    rng = np.random.default_rng(args.semente)
    weights, nblocks = draw_weights(data, lambda f: ('coarse', producers[0], f), args.tamanho_bloco, args.modo,
                                    args.reamostras, rng)
    boot = {(m, p, f): metrics(data[(m, p, f)], weights[f]) for (m, p) in available for f in FOLDS}

    def gain(a, b, p, k, source):
        s = SIGN.get(k, 1.0)
        if source == 'obs':
            return np.array([s * (observed[(a, p, f)][k] - observed[(b, p, f)][k]) for f in FOLDS])
        return np.mean([s * (boot[(a, p, f)][k] - boot[(b, p, f)][k]) for f in FOLDS], axis=0)

    comparisons = []
    main = [m for m in MAIN if m in methods]
    for p in producers:
        for m in methods[1:]:
            if (m, p) in available:
                comparisons.append((m, 'coarse', p, 'principal' if m in MAIN else 'referencia'))
        for i, a in enumerate(main):
            for b in main[i + 1:]:
                if (a, p) in available and (b, p) in available:
                    comparisons.append((a, b, p, 'principal'))
        for a, b in [('samrefiner_pp_hf', 'samrefiner_hf_base'), ('samrefiner_pp_hf_gt', 'samrefiner_hf'),
                     ('samrefiner_pp_hf', 'samrefiner_pp_hf_gt'),
                     ('segrefiner', 'segrefiner_pretrain')]:
            if (a, p) in available and (b, p) in available and (a, b, p, 'principal') not in comparisons:
                comparisons.append((a, b, p, 'referencia'))

    def summary(obs, star):
        return dict(gain_mean=float(obs.mean()), gain_std=float(obs.std(ddof=1)),
                    folds_positive=int((obs > 0).sum()), folds_negative=int((obs < 0).sum()),
                    ci95_low=float(np.percentile(star, 2.5)), ci95_high=float(np.percentile(star, 97.5)),
                    boot_mean=float(star.mean()))

    out = []
    for a, b, p, family in comparisons:
        for k in METRICS:
            va = [observed[(a, p, f)][k] for f in FOLDS]
            vb = [observed[(b, p, f)][k] for f in FOLDS]
            out.append(dict(family=family, producer=p, method_a=a, method_b=b, metric=k,
                            a_mean=np.mean(va), a_std=np.std(va, ddof=1), b_mean=np.mean(vb), b_std=np.std(vb, ddof=1),
                            delta_mean=float(np.mean(np.subtract(va, vb))),
                            **summary(gain(a, b, p, k, 'obs'), gain(a, b, p, k, 'boot')),
                            blocks=sum(nblocks.values()), patches=sum(len(data[(a, p, f)]['patch_id']) for f in FOLDS)))
    transfer = []
    if TRANSFER in producers:
        for m in methods[1:]:
            if all((m, p) in available for p in KNOWN + [TRANSFER]):
                for k in METRICS:
                    obs = gain(m, 'coarse', TRANSFER, k, 'obs') - np.mean(
                        [gain(m, 'coarse', p, k, 'obs') for p in KNOWN], axis=0)
                    star = gain(m, 'coarse', TRANSFER, k, 'boot') - np.mean(
                        [gain(m, 'coarse', p, k, 'boot') for p in KNOWN], axis=0)
                    transfer.append(dict(family='principal' if m in MAIN else 'referencia', method=m, metric=k,
                                         gain_transfer=float(np.mean(gain(m, 'coarse', TRANSFER, k, 'obs'))),
                                         gain_known=float(np.mean([gain(m, 'coarse', p, k, 'obs') for p in KNOWN])),
                                         contrast_mean=float(obs.mean()), contrast_std=float(obs.std(ddof=1)),
                                         folds_positive=int((obs > 0).sum()),
                                         ci95_low=float(np.percentile(star, 2.5)),
                                         ci95_high=float(np.percentile(star, 97.5))))

    sfx = args.sufixo
    with open(TABLES / f'comparacoes{sfx}.csv', 'w', newline='') as fh:
        writer = csv.DictWriter(fh, list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    if transfer:
        with open(TABLES / f'transferencia_contraste{sfx}.csv', 'w', newline='') as fh:
            writer = csv.DictWriter(fh, list(transfer[0]))
            writer.writeheader()
            writer.writerows(transfer)
    info = dict(reamostras=args.reamostras, semente=args.semente, numpy=np.__version__,
                unidade=('patch' if args.tamanho_bloco == 0 else f'célula de {args.tamanho_bloco} km'),
                modo=args.modo, unidades_por_estrato=nblocks, origens=producers,
                metodos_completos=methods[1:], metodos_incompletos=incomplete, comparacoes=len(comparisons),
                intervalo='percentis 2,5 e 97,5 da média dos ganhos por fold; individual, sem correção',
                sinal='ganho positivo = melhora; GTC com sinal invertido')
    (TABLES / f'estatistica{sfx}.json').write_text(json.dumps(info, indent=1, ensure_ascii=False))
    bias = max(abs(r['boot_mean'] - r['gain_mean']) for r in out)
    print(f'origens {producers}; completos {methods[1:]}; incompletos {incomplete}; blocos {nblocks}; '
          f'{len(out)} linhas; maior |média bootstrap − observado| = {100 * bias:.3f} p.p.')
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reamostras', type=int, default=10000)
    parser.add_argument('--semente', type=int, default=20261125)
    parser.add_argument('--tamanho-bloco', type=int, default=DEFAULT_BLOCK_KM)
    parser.add_argument('--modo', choices=MODES, default='area')
    parser.add_argument('--sufixo', default='')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
