#!/usr/bin/env python3
"""Gera os correlogramas complementares do Apêndice D em PDF, SVG e CSV.

Uso: python3 -B texto_final2026/scripts/gerar_correlogramas.py
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tabelas" / "parcelas"
FIGURES = ROOT / "figuras" / "complementares"
sys.path.insert(0, str(ROOT.parent / "texto_final" / "scripts" / "parcelas"))
import blocos_espaciais as spatial

METRICS = {"biou": "Boundary IoU", "gtc": "GTC", "ap50": r"AP$_{50}$", "ar50": r"AR$_{50}$"}
PRODUCERS = {
    "hrnet": ("HRNet", "#21619D", "o"),
    "unet2d": ("U-Net 2D", "#A14D13", "s"),
    "neurofuser_cnn": ("NeuroFuser CNN", "#23765E", "^"),
}
INK, MUTED, GRID = "#26323B", "#66737D", "#E6EAED"


def values(row):
    area = float(row["pred_area"])
    valid = int(row["valid"]) > 0
    return {
        "biou": float(row["b_inter"]) / max(float(row["b_union"]), 1),
        "gtc": float(row["gtc_weighted"]) / area if area > 0 else None,
        "ap50": float(row["ap"]) if valid else None,
        "ar50": float(row["ar"]) if valid else None,
    }


def correlations(meta):
    rows = defaultdict(dict)
    with (TABLES / "por_patch.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            if row["method"] in {"coarse", "cascadepsp"}:
                rows[row["producer"], row["method"]][int(row["patch_id"])] = values(row)

    # Reutiliza o mesmo cálculo e as mesmas coordenadas da Figura 16.
    # Cada subconjunto é padronizado e pareado apenas entre seus próprios patches.
    by_sample = defaultdict(dict)
    for producer in PRODUCERS:
        coarse = rows[producer, "coarse"]
        refined = rows[producer, "cascadepsp"]
        if coarse.keys() != meta.keys() or refined.keys() != meta.keys():
            raise ValueError(f"Predições incompletas para {producer}")
        for metric in METRICS:
            patch_ids = frozenset(i for i in coarse if None not in (coarse[i][metric], refined[i][metric]))
            initial = {i: coarse[i][metric] for i in patch_ids}
            direction = -1 if metric == "gtc" else 1
            gain = {i: direction * (refined[i][metric] - initial[i]) for i in patch_ids}
            by_sample[patch_ids][f"inicial|{producer}|{metric}"] = initial
            by_sample[patch_ids][f"ganho|cascadepsp|{producer}|{metric}"] = gain

    return [
        row
        for patch_ids, series in by_sample.items()
        for row in spatial.correlogram({i: meta[i] for i in patch_ids}, series)
    ]


def draw(rows, block_km, limit):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.4, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "svg.fonttype": "none", "svg.hashsalt": "pastis-tcc-correlogramas-metricas",
    })
    by_series = defaultdict(list)
    for row in rows:
        midpoint = (row["d_min_km"] + row["d_max_km"]) / 2
        by_series[row["serie"]].append((midpoint, row["correlacao"]))

    fig, axes = plt.subplots(4, 2, figsize=(6.3, 5.2), sharex=True, sharey="col")
    fig.subplots_adjust(left=0.125, right=0.985, top=0.90, bottom=0.15, wspace=0.26, hspace=0.54)
    for index, (metric, label) in enumerate(METRICS.items()):
        initial, gain = axes[index]
        initial.set_title(label, loc="left", pad=3)
        for producer, (origin, color, marker) in PRODUCERS.items():
            for ax, prefix in ((initial, "inicial"), (gain, "ganho|cascadepsp")):
                x, y = zip(*by_series[f"{prefix}|{producer}|{metric}"])
                ax.plot(x, y, label=origin, color=color, marker=marker, markersize=2.8, linewidth=1)

        for ax in (initial, gain):
            ax.axhline(0, color=MUTED, linewidth=0.65, zorder=1)
            ax.grid(axis="y", color=GRID, linewidth=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#C7CED3")
            ax.set_xlim(0, 53)
            ax.set_xticks(range(0, 51, 10))
            ax.tick_params(length=2, pad=2)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",").replace("-", "−")))
        gain.axvline(block_km, color=MUTED, linestyle="--", linewidth=0.8, zorder=1)
        for level in (-limit, limit):
            gain.axhline(level, color=MUTED, linestyle=":", linewidth=0.85, zorder=1)

    for ax, heading in zip(axes[0], ("Máscara inicial", "Ganho com CascadePSP")):
        bounds = ax.get_position()
        fig.text((bounds.x0 + bounds.x1) / 2, 0.977, heading, ha="center", va="top", fontsize=8.5)
    fig.supylabel("Correlação espacial", x=0.018, fontsize=8)
    fig.supxlabel("Distância entre os centros dos patches (km)", y=0.066, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    stem = FIGURES / "correlogramas_metricas"
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Title": "Correlogramas espaciais por métrica", "CreationDate": None})
    fig.savefig(stem.with_suffix(".svg"), metadata={"Title": "Correlogramas espaciais por métrica", "Date": None})
    plt.close(fig)


def main():
    rows = correlations(spatial.patches())
    with (TABLES / "correlogramas_metricas.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    protocol = json.loads((TABLES / "blocos_resumo.json").read_text())
    draw(rows, protocol["tamanho_escolhido_km"], protocol["limite_correlacao"])


if __name__ == "__main__":
    main()
