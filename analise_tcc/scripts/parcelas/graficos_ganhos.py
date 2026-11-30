"""Gera os gráficos de ganhos por origem e por faixa de IoU inicial em PDF e SVG.

Uso: python3 texto_final/scripts/parcelas/graficos_ganhos.py
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
PRODUCERS = {
    "hrnet": "HRNet",
    "unet2d": "U-Net 2D",
    "sintetica": "Sintéticas",
    "neurofuser_cnn": "NeuroFuser CNN",
}
METHODS = {
    "cascadepsp": ("CascadePSP", "#21619D", "o", "-"),
    "segrefiner": ("SegRefiner", "#A14D13", "s", "--"),
    "samrefiner_pp_hf": ("HyperFree-B", "#23765E", "^", ":"),
}
DETAIL_METHODS = ("cascadepsp", "segrefiner")
METRICS = {
    "iou": "IoU",
    "boundary_iou": "Boundary IoU",
    "gtc": "GTC (redução)",
    "ap": r"AP$_{50}$",
    "ar": r"AR$_{50}$",
}
QUALITY_METRICS = ("iou", "boundary_iou", "ap", "ar")
INK, MUTED, GRID, SPINE = "#26323B", "#66737D", "#E6EAED", "#C7CED3"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def interval(row, center):
    return tuple(100 * float(row[key] or "nan") for key in (center, "ci95_low", "ci95_high"))


def forest_data(tables):
    comparisons = defaultdict(dict)
    for row in read_rows(tables / "comparacoes.csv"):
        producer, method, metric = row["producer"], row["method_a"], row["metric"]
        if (row["family"] == "principal" and row["method_b"] == "coarse"
                and producer in PRODUCERS and method in METHODS and metric in METRICS):
            comparisons[producer, method][metric] = interval(row, "gain_mean")

    folds = defaultdict(dict)
    for row in read_rows(tables / "metricas_por_fold.csv"):
        folds[row["producer"], row["method"]][int(row["fold"])] = row

    data = {}
    for (producer, method), gains in comparisons.items():
        initial, refined = folds[producer, "coarse"], folds[producer, method]
        if initial.keys() != refined.keys() or len(initial) != 5:
            raise ValueError(f"Folds incompletos em {producer}/{method}.")
        data[producer, method] = {}
        for metric in METRICS:
            direction = -1 if metric == "gtc" else 1
            by_fold = [100 * direction * (float(refined[f][metric]) - float(initial[f][metric]))
                       for f in sorted(initial)]
            data[producer, method][metric] = (*gains[metric], by_fold)
    if not data:
        raise ValueError("Comparações principais com as máscaras iniciais ausentes.")
    return data


def quality_data(tables):
    data, bands = defaultdict(dict), defaultdict(dict)
    for row in read_rows(tables / "faixas_qualidade.csv"):
        producer, method, metric = row["producer"], row["method"], row["metric"]
        if producer not in PRODUCERS or method not in METHODS or metric not in QUALITY_METRICS:
            continue
        lower = float(row["band_low"])
        band = (row["band"], int(row["patches"]))
        if bands[producer].setdefault(lower, band) != band:
            raise ValueError(f"Rótulo ou número de patches divergente em {producer}, faixa {row['band']}.")
        data[producer, method, metric][lower] = interval(row, "gain") if band[1] else (np.nan,) * 3
    if not data:
        raise ValueError("Ganhos por faixa de IoU inicial ausentes.")
    return data, bands


def decimal(value, _):
    return f"{value:g}".replace(".", ",").replace("-", "−")


def style_axes(ax, numeric_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=numeric_axis, color=GRID, lw=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(SPINE)
    ax.spines[["bottom", "left"]].set_linewidth(0.6)
    ax.tick_params(length=2.3, width=0.55, pad=2.5, labelsize=6.4)


def forest_rows(data, methods):
    headings, rows = [], []
    current = 0
    for producer, label in PRODUCERS.items():
        available = [method for method in methods if (producer, method) in data]
        if available:
            headings.append((current, label))
            rows.extend((current + i, producer, method) for i, method in enumerate(available, start=1))
            current += len(available) + 1.30
    return headings, rows


def draw_forest_panel(axes, data, headings, rows):
    for ax, (metric, label) in zip(axes, METRICS.items()):
        style_axes(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.set_title(label, fontsize=7.2, pad=4)
        ax.tick_params(axis="y", length=0, pad=3, labelsize=6.5, labelcolor=INK)
        ax.xaxis.set_major_formatter(FuncFormatter(decimal))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2, steps=[1, 2, 2.5, 5, 10]))
        ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
        values = [0.0]
        for y, producer, method in rows:
            point, low, high, folds = data[producer, method][metric]
            values.extend((point, low, high, *folds))
            _, color, marker, _ = METHODS[method]
            ax.plot(folds, [y] * len(folds), "|", color=MUTED, ms=5.5, mew=0.65, zorder=2)
            ax.plot([low, high], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=3)
            ax.plot(point, y, marker=marker, color=color, ms=4.0, zorder=4)
        low, high = np.nanmin(values), np.nanmax(values)
        pad = 0.08 * (high - low or 1.0)
        ax.set_xlim(low - pad, high + pad)

    axes[0].set_yticks([y for y, _, _ in rows], [METHODS[m][0] for _, _, m in rows])
    axes[0].set_ylim(rows[-1][0] + 0.65, -0.5)
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    for y, label in headings:
        axes[0].annotate(label, (0.013, y), xycoords=("figure fraction", "data"),
                         va="center", fontsize=7, weight="bold")


def draw_forest(data):
    detail = forest_rows(data, DETAIL_METHODS)
    panels = [(None, detail)]

    left, right, bottom, gap = 0.164, 0.99, 0.49, 0.50
    top = 0.36 if len(panels) > 1 else 0.18
    heights = [(rows[-1][0] + 1.15) * 0.151 for _, (_, rows) in panels]
    height = top + sum(heights) + gap * (len(panels) - 1) + bottom
    fig = plt.figure(figsize=(6.3, height))
    grid = fig.add_gridspec(len(panels), len(METRICS), height_ratios=heights,
                           left=left, right=right, top=1 - top / height, bottom=bottom / height,
                           hspace=gap * len(panels) / sum(heights), wspace=0.17)
    for i, (title, (headings, rows)) in enumerate(panels):
        axes = [fig.add_subplot(grid[i, 0])]
        axes.extend(fig.add_subplot(grid[i, j], sharey=axes[0]) for j in range(1, len(METRICS)))
        draw_forest_panel(axes, data, headings, rows)
        if title:
            y = axes[0].get_position().y1 + 0.28 / height
            fig.text(0.013, y, title, va="top", fontsize=8, weight="bold")

    center = (left + 0.99) / 2
    fig.supxlabel("Ganho em relação à máscara inicial (p.p.)", x=center, y=0.21 / height, fontsize=7)
    handles = [
        Line2D([], [], color=MUTED, marker="o", ms=4.3, lw=1.6, label="média dos cinco folds e IC95%"),
        Line2D([], [], color=MUTED, marker="|", ms=5.5, lw=0, label="ganho de cada fold"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(center, 0),
               ncol=2, frameon=False, fontsize=6.5)
    return fig


def draw_quality(data, bands, allowed=METHODS):
    selected = [(producer, method) for producer, method, _ in data if method in allowed]
    producers = [p for p in PRODUCERS if any(producer == p for producer, _ in selected)]
    methods = [m for m in allowed if any(method == m for _, method in selected)]
    offsets = np.linspace(-0.12, 0.12, len(methods)) if len(methods) > 1 else [0]
    fig, axes = plt.subplots(len(QUALITY_METRICS), len(producers), figsize=(6.3, 6.2),
                             sharex="col", sharey="row", squeeze=False)
    fig.subplots_adjust(left=0.086, right=0.988, top=0.961, bottom=0.127, wspace=0.10, hspace=0.19)
    for column, producer in enumerate(producers):
        lowers = sorted(bands[producer])
        x = np.arange(len(lowers))
        axes[0, column].set_title(PRODUCERS[producer], fontsize=7.6, pad=4)
        for i, metric in enumerate(QUALITY_METRICS):
            ax = axes[i, column]
            style_axes(ax, "y")
            ax.axhline(0, color=MUTED, lw=0.7, zorder=1)
            ax.set_xlim(-0.5, len(lowers) - 0.5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            ax.yaxis.set_major_formatter(FuncFormatter(decimal))
            for method, offset in zip(methods, offsets):
                series = data.get((producer, method, metric))
                if series is None:
                    continue
                point, low, high = np.array([series.get(lo, (np.nan,) * 3) for lo in lowers]).T
                _, color, marker, line = METHODS[method]
                ax.vlines(x + offset, low, high, color=color, lw=1.0, zorder=3)
                ax.plot(x + offset, point, color=color, linestyle=line, marker=marker,
                        ms=3.55, lw=0.9, zorder=4)
        labels = [f"{band}\n({n})" for band, n in (bands[producer][lo] for lo in lowers)]
        axes[-1, column].set_xticks(x, labels)
        axes[-1, column].tick_params(axis="x", labelsize=5.3 if len(producers) <= 3 else 4.3, labelcolor=INK)

    for ax, metric in zip(axes[:, 0], QUALITY_METRICS):
        ax.set_ylabel(f"Ganho de {METRICS[metric]} (p.p.)", fontsize=7)
    center = (0.086 + 0.988) / 2
    fig.supxlabel("Faixa de IoU da máscara inicial (número de patches)", x=center, y=0.049, fontsize=7.2)
    handles = [Line2D([], [], label=label, color=color, marker=marker, linestyle=line, lw=0.9, ms=3.55)
               for method in methods for label, color, marker, line in [METHODS[method]]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(center, 0.006),
               ncol=len(handles), frameon=False, fontsize=6.8)
    return fig


def save(fig, destination, name, title):
    fig.savefig(destination / f"{name}.pdf", metadata={"Title": title, "CreationDate": None, "ModDate": None})
    fig.savefig(destination / f"{name}.svg", metadata={"Title": title, "Date": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabelas", type=Path, default=ROOT / "tabelas" / "parcelas")
    parser.add_argument("--destino", type=Path, default=ROOT / "figuras" / "complementares")
    args = parser.parse_args()
    forest = forest_data(args.tabelas)
    quality, bands = quality_data(args.tabelas)
    args.destino.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "pastis-tcc-ganhos",
    })
    save(draw_forest(forest), args.destino, "ganhos_forest", "Ganhos dos refinadores com IC95% do bootstrap por blocos")
    save(draw_quality(quality, bands, DETAIL_METHODS), args.destino, "ganhos_faixas",
         "Ganhos de CascadePSP e SegRefiner por faixa de qualidade inicial")
    save(draw_quality(quality, bands), args.destino, "ganhos_faixas_completo",
         "Ganhos dos refinadores por faixa de qualidade inicial")


if __name__ == "__main__":
    main()
