#!/usr/bin/env python3
"""Gera o resumo e o gráfico de fusões para os pares refinador/origem completos.

Uso: python3 -B texto_final2026/scripts/gerar_analise_fusoes.py
Entradas: por_patch.csv, fontes.json, blocos.csv, estatistica.json e as
máscaras das campanhas. Para incluir a origem sintética já consolidada,
informe também --sintetica-coarse com a pasta que contém masks/.
"""

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tabelas" / "parcelas"
PLOT = ROOT / "figuras" / "complementares" / "analise_fusoes.pdf"
PLOT_FULL = PLOT.with_name("analise_fusoes_completa.pdf")
PRODUCERS = {
    "hrnet": "HRNet",
    "unet2d": "U-Net 2D",
    "neurofuser_cnn": "NeuroFuser CNN",
    "sintetica": "Sintéticas",
}
REFINERS = {
    "cascadepsp": ("CascadePSP", "#21619D", "o"),
    "segrefiner": ("SegRefiner", "#A14D13", "s"),
    "samrefiner_pp_hf": ("SAMRefiner++ HyperFree-B", "#23765E", "^"),
}
COUNTS = (
    "pares_fundidos_inicial", "pares_fundidos_refinada", "pares_separados",
    "pares_perda_cobertura", "novas_fusoes", "patches",
)
METRICS = ("reducao_percentual", "saldo_por_patch")
THRESHOLDS = (0.25, 0.50, 0.75)
BLOCK_SIZES = (10, 25, 40)
CONNECTIVITY = np.ones((3, 3), dtype=bool)


def maiores_intersecoes(parcelas, areas, mascara):
    """Componente de maior interseção e cobertura por parcela, omitindo o fundo."""
    componentes, numero = ndimage.label(mascara, structure=CONNECTIVITY)
    largura = numero + 1
    cruzamento = parcelas * largura + componentes
    intersecoes = np.bincount(
        cruzamento.ravel(), minlength=len(areas) * largura,
    ).reshape(-1, largura)
    intersecoes[:, 0] = 0
    return intersecoes.argmax(axis=1)[1:], intersecoes.max(axis=1)[1:] / areas[1:]


def pares_fundidos(associacao):
    grupos = defaultdict(list)
    for parcela in np.flatnonzero(associacao):
        grupos[associacao[parcela]].append(parcela)
    return {par for grupo in grupos.values() for par in combinations(grupo, 2)}


def transicoes(inicial, refinada, limiar):
    antes, depois = (np.where(cobertura > limiar, componente, 0)
                     for componente, cobertura in (inicial, refinada))
    fusoes_antes, fusoes_depois = pares_fundidos(antes), pares_fundidos(depois)
    desapareceram = fusoes_antes - fusoes_depois
    separados = sum(depois[a] > 0 and depois[b] > 0 for a, b in desapareceram)
    return (len(fusoes_antes), len(fusoes_depois), separados,
            len(desapareceram) - separados, len(fusoes_depois - fusoes_antes))


def estimativas(totais):
    antes, depois, separados, _, novas, patches = np.moveaxis(totais, -1, 0)
    reducao = np.divide(
        100 * (antes - depois), antes,
        out=np.full_like(antes, np.nan, dtype=float), where=antes > 0,
    )
    return np.stack((reducao, (separados - novas) / patches), axis=-1)


def contar(pastis, sintetic_dir, grid):
    root = pastis.parent / "experiments" / "parcel_refinement_median_20261031"
    inputs = root / "hrnet_median_oof_20261031" / "inputs"
    coarse = {
        "hrnet": root / "hrnet_median_oof_20261031/coarse/official_out_of_fold",
        "unet2d": root / "unet2d_median_oof_20261108/coarse/official_out_of_fold",
        "neurofuser_cnn": root / "neurofuser_cnn_cross_validation_20261115/coarse/official_out_of_fold",
        "sintetica": sintetic_dir,
    }
    sources = json.loads((TABLES / "fontes.json").read_text())["found"]
    rows = defaultdict(dict)
    with (TABLES / "por_patch.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] in ("coarse", *REFINERS):
                rows[row["producer"], row["method"]][int(row["patch_id"])] = row

    available = {
        producer: [method for method in REFINERS if rows[producer, method].keys() == grid.keys()]
        for producer in PRODUCERS
    }
    available = {producer: methods for producer, methods in available.items() if methods}
    if not available:
        raise ValueError("Nenhuma combinação refinador/origem cobre os patches do bootstrap.")
    for producer in available:
        if rows[producer, "coarse"].keys() != grid.keys():
            raise ValueError(f"Máscaras iniciais incompletas: {producer}")
        if coarse[producer] is None:
            raise ValueError("Informe --sintetica-coarse para a origem sintética consolidada.")

    def read_mask(folder, patch, valid, interior, row):
        mask = np.load(folder / "masks" / f"{patch}.npy")
        if mask.shape != valid.shape:
            raise ValueError(f"Grade incompatível para {folder}, patch {patch}.")
        mask = (mask == 1) & valid
        if mask.sum() != int(row["pred_area"]) or (mask & interior).sum() != int(row["tp"]):
            raise ValueError(f"Máscara de {folder}, patch {patch}, diverge da consolidação.")
        return mask

    data = defaultdict(list)
    for patch in grid:
        target = np.load(inputs / "targets" / f"{patch}.npy")
        instances = np.load(pastis / "INSTANCE_ANNOTATIONS" / f"INSTANCES_{patch}.npy")
        valid, interior = target != 19, target == 1
        if target.shape != instances.shape or np.any(instances[interior] <= 0):
            raise ValueError(f"Anotações de instância incompatíveis no patch {patch}.")
        ids = np.unique(np.r_[0, instances[interior]])
        parcels = np.searchsorted(ids, np.where(interior, instances, 0))
        areas = np.bincount(parcels.ravel(), minlength=len(ids))
        for producer, methods in available.items():
            baseline = rows[producer, "coarse"][patch]
            initial = maiores_intersecoes(
                parcels, areas, read_mask(coarse[producer], patch, valid, interior, baseline),
            )
            for method in methods:
                row = rows[producer, method][patch]
                folder = Path(sources[f"{method}|split_{row['split']}|{producer}"])
                refined = maiores_intersecoes(
                    parcels, areas, read_mask(folder, patch, valid, interior, row),
                )
                for threshold in THRESHOLDS:
                    data[producer, method, threshold].append(
                        (*transicoes(initial, refined, threshold), 1),
                    )
    return {key: np.array(counts, dtype=float) for key, counts in data.items()}


def bootstrap(grid, data, settings):
    summary = []
    for size in BLOCK_SIZES:
        strata = defaultdict(set)
        column = f"celula_{size}km"
        for row in grid.values():
            strata[row["tile"]].add(row[column])
        cells = [cell for tile in sorted(strata) for cell in sorted(strata[tile])]
        indices = {cell: i for i, cell in enumerate(cells)}
        per_patch = [indices[row[column]] for row in grid.values()]
        rng = np.random.default_rng(settings["semente"])
        weights = np.concatenate([
            rng.multinomial(len(strata[tile]), np.full(len(strata[tile]), 1 / len(strata[tile])),
                            size=settings["reamostras"])
            for tile in sorted(strata)
        ], axis=1).astype(float)
        for (producer, method, threshold), counts in data.items():
            if size != 25 and threshold != 0.5:
                continue
            by_cell = np.zeros((len(cells), len(COUNTS)))
            np.add.at(by_cell, per_patch, counts)
            totals = by_cell.sum(axis=0)
            replicas = estimativas(weights @ by_cell)
            row = dict(origem=producer, refinador=method, limiar=threshold, bloco_km=size,
                       **dict(zip(COUNTS, map(int, totals))))
            for index, (metric, point) in enumerate(zip(METRICS, estimativas(totals))):
                series = replicas[:, index]
                interval = np.percentile(series, [2.5, 97.5]) if np.isfinite(series).all() else [np.nan, np.nan]
                row.update({metric: point, f"{metric}_ic_inf": interval[0], f"{metric}_ic_sup": interval[1]})
            summary.append(row)
    return summary


def plot(summary, destination, included):
    rows = {(row["origem"], row["refinador"]): row for row in summary
            if row["limiar"] == 0.5 and row["bloco_km"] == 25 and row["refinador"] in included}
    methods = [method for method in included if any(m == method for _, m in rows)]
    origins = [origin for origin in PRODUCERS if any(p == origin for p, _ in rows)]
    width = 0.61
    positions = np.linspace(-width / 2, width / 2, len(methods)) if len(methods) > 1 else [0]
    ink, muted, grid = "#26323B", "#66737D", "#E6EAED"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "text.color": ink,
        "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": ink, "pdf.fonttype": 42,
    })
    height = 1.02 + (0.43 + 0.045 * (len(methods) - 1)) * len(origins)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, height), sharey=True)
    fig.subplots_adjust(left=0.195, right=0.98, top=1 - 0.30 / height,
                        bottom=0.51 / height, wspace=0.20)
    titles = ("Redução de pares fundidos (%)", "Saldo de separações por patch")
    for ax, metric, title in zip(axes, METRICS, titles):
        # Mantém visíveis os ganhos pequenos quando o HyperFree tem perdas muito maiores.
        centre = 50 if metric == "reducao_percentual" else 10
        if any(row[f"{metric}_ic_inf"] < -10 * centre for row in rows.values()):
            ax.set_xscale("symlog", linthresh=centre)
            ticks = [-1500, -200, 0, 50] if centre == 50 else [-250, -30, 0, 5]
            ax.set_xticks(ticks)
        ax.set_title(title, loc="left", fontsize=8.2, pad=7)
        ax.axvline(0, color=muted, lw=0.8, zorder=1)
        ax.grid(axis="x", color=grid, lw=0.6)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2.5, width=0.6)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#C7CED3")
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda val, _: f"{val:g}".replace(".", ",").replace("-", "−"),
        ))
        ax.margins(x=0.055)
        for i, origin in enumerate(origins):
            for method, offset in zip(methods, positions):
                row = rows.get((origin, method))
                if row is None or not np.isfinite(row[metric]):
                    continue
                _, color, marker = REFINERS[method]
                y = i + offset
                low, high = row[f"{metric}_ic_inf"], row[f"{metric}_ic_sup"]
                ax.plot([low, high], [y, y], color=color, lw=1.7, solid_capstyle="round", zorder=3)
                ax.plot(row[metric], y, marker=marker, ms=4.7, color=color, zorder=4)
    axes[0].set_yticks(range(len(origins)), [PRODUCERS[origin] for origin in origins])
    axes[0].set_ylim(len(origins) - 0.48, -0.52)
    handles = [plt.Line2D([], [], color=color, marker=marker, lw=1.5, ms=4.5, label=label)
               for method in methods for label, color, marker in [REFINERS[method]]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.587, 0.04),
               ncol=len(handles), frameon=False, fontsize=7.6, columnspacing=1.4)
    fig.savefig(destination, metadata={"Title": "Fusão e separação de pares de parcelas",
                                      "CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pastis", type=Path, default=Path("/mnt/ssd1tb/pastis/PASTIS"))
    parser.add_argument("--sintetica-coarse", type=Path)
    args = parser.parse_args()
    with (TABLES / "blocos.csv").open(newline="") as f:
        grid = {int(row["patch_id"]): row for row in csv.DictReader(f)}
    settings = json.loads((TABLES / "estatistica.json").read_text())
    summary = bootstrap(grid, contar(args.pastis, args.sintetica_coarse, grid), settings)
    plot(summary, PLOT, ("cascadepsp", "segrefiner"))
    plot(summary, PLOT_FULL, REFINERS)
    output = TABLES / "analise_fusoes.csv"
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"{len(summary)} combinações gravadas em {output.name}. Figuras: {PLOT.name} e {PLOT_FULL.name}.")


if __name__ == "__main__":
    main()
