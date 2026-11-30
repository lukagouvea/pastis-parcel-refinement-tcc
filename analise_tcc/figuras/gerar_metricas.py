#!/usr/bin/env python3
"""Gera diagramas científicos vetoriais para as métricas por pixels e a GTC.

Os exemplos são sintéticos e suas contagens são calculadas a partir de máscaras
binárias. A checagem usa a implementação congelada do benchmark do projeto.
Nenhum dado experimental, peso ou imagem de satélite é necessário.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
import subprocess
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy import ndimage


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
from fontes_figuras import configurar_fontes

FIGURES = Path(__file__).resolve().parent
BENCHMARK = ROOT / (
    "experimentos/experimentos_pastis_refinamento_20261013/"
    "pastis-refinement/reports/refinement_comparison_20261008/"
    "scripts/four_metrics.py"
)

INK = "#17242B"
MUTED = "#47545C"
RULE = "#CBD1D4"
GRID = "#D0D5D8"
PREDICTION = "#005B8F"
REFERENCE = "#9A6200"
REGIONS = {
    "tp": ("#92D3B6", "#12705C", None),
    "fp": ("#B3D7EE", PREDICTION, "///"),
    "fn": ("#F9D897", REFERENCE, "..."),
    "tn": ("#FAFAFA", "#9DA6AA", None),
}

configurar_fontes(latex=True)
matplotlib.rcParams.update(
    {
        "svg.fonttype": "path",
        "svg.hashsalt": "tcc-metricas-20261013",
        "pdf.fonttype": 42,
        "hatch.linewidth": 0.65,
        "savefig.facecolor": "white",
    }
)


def decimal(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


class Diagram:
    def __init__(self, name: str, title: str, height: int, description: str):
        self.name, self.title, self.description = name, title, description
        self.width, self.height = 1200, height
        self.figure = plt.figure(figsize=(12, height / 100), dpi=100)
        self.axes = self.figure.add_axes([0, 0, 1, 1])
        self.axes.set_xlim(0, self.width)
        self.axes.set_ylim(height, 0)
        self.axes.set_axis_off()

    def text(
        self,
        x: float,
        y: float,
        value: str,
        *,
        size: float = 16,
        color: str = INK,
        align: str = "left",
        weight: str = "normal",
        max_width: float | None = None,
    ):
        if value.startswith("$") and value.endswith("$") and r"\frac" in value:
            value = r"$\displaystyle " + value[1:]
        artist = self.axes.text(
            x,
            y,
            value,
            fontsize=size,
            color=color,
            ha=align,
            va="center",
            fontweight=weight,
        )
        if max_width:
            width = artist.get_window_extent(renderer=self.figure.canvas.get_renderer()).width
            if width > max_width:
                artist.set_fontsize(size * max_width / width)
        return artist

    def line(self, x1, y1, x2, y2, *, color=RULE, width=0.8, style="solid"):
        self.axes.plot(
            [x1, x2], [y1, y2], color=color, linewidth=width, linestyle=style
        )

    def legend(self, x, y, region, text, *, size=15):
        fill, stroke, hatch = REGIONS[region]
        self.axes.add_patch(
            Rectangle(
                (x, y - 10),
                23,
                20,
                facecolor=fill,
                edgecolor=stroke,
                linewidth=0.7,
                hatch=hatch,
            )
        )
        self.text(x + 35, y, text, size=size)

    def mask_legend(self, y):
        self.line(102, y, 138, y, color=PREDICTION, width=2)
        self.text(150, y, r"$P$: predição", size=16)
        self.line(493, y, 529, y, color=REFERENCE, width=2, style=(0, (4.2, 2.4)))
        self.text(541, y, r"$G$: referência", size=16)
        self.legend(935, y, "tp", r"$P\cap G$", size=17)

    def grid(self, prediction, truth, x, y, cell, *, active=None, outlines=True, outline_masks=None):
        active = set(REGIONS) if active is None else set(active)
        rows, cols = truth.shape
        regions = np.full(truth.shape, "tn", dtype="<U2")
        regions[prediction & truth] = "tp"
        regions[prediction & ~truth] = "fp"
        regions[~prediction & truth] = "fn"

        for row in range(rows):
            for col in range(cols):
                key = regions[row, col]
                fill, stroke, hatch = REGIONS[key]
                if key not in active:
                    fill, stroke, hatch = "#FAFAFA", GRID, None
                self.axes.add_patch(
                    Rectangle(
                        (x + col * cell, y + row * cell),
                        cell,
                        cell,
                        facecolor=fill,
                        edgecolor="none",
                    )
                )
                if hatch:
                    self.axes.add_patch(
                        Rectangle(
                            (x + col * cell, y + row * cell),
                            cell,
                            cell,
                            facecolor="none",
                            edgecolor=stroke,
                            linewidth=0,
                            hatch=hatch,
                        )
                    )
        for row in range(rows + 1):
            self.line(x, y + row * cell, x + cols * cell, y + row * cell, color=GRID, width=0.45)
        for col in range(cols + 1):
            self.line(x + col * cell, y, x + col * cell, y + rows * cell, color=GRID, width=0.45)

        # Os contornos são desenhados sobre os componentes retangulares das máscaras originais.
        outline_prediction, outline_truth = (prediction, truth) if outline_masks is None else outline_masks
        for mask, color, style in (
            (outline_truth, REFERENCE, (0, (4.2, 2.4))),
            (outline_prediction, PREDICTION, "solid"),
        ):
            labels, count = ndimage.label(mask)
            for index in range(1, count + 1):
                rr, cc = np.where(labels == index)
                top, bottom = int(rr.min()), int(rr.max()) + 1
                left, right = int(cc.min()), int(cc.max()) + 1
                assert (bottom - top) * (right - left) == len(rr)
                self.axes.add_patch(
                    Rectangle(
                        (x + left * cell, y + top * cell),
                        (right - left) * cell,
                        (bottom - top) * cell,
                        fill=False,
                        edgecolor=color if outlines else "#80898E",
                        linewidth=2.0 if outlines else 1.05,
                        linestyle=style,
                        zorder=3 if outline_masks is not None else 1,
                    )
                )

    def save(self, output: Path, preview: Path | None):
        # A mesma figura origina SVG e PDF: não há rasterização de painéis.
        self.figure.savefig(
            output / (self.name + ".svg"),
            metadata={
                "Title": self.title,
                "Description": self.description,
                "Creator": "Projeto TCC; exemplo sintético calculado com gerar_metricas.py",
                "Date": "2026-10-13",
            },
        )
        self.figure.savefig(
            output / (self.name + ".pdf"),
            metadata={
                "Title": self.title,
                "Subject": self.description,
                "Creator": "figuras/gerar_metricas.py",
                "CreationDate": None,
                "ModDate": None,
            },
        )
        svg_path = output / (self.name + ".svg")
        tree = ET.parse(svg_path)
        svg = tree.getroot()
        namespace = "http://www.w3.org/2000/svg"
        ET.register_namespace("", namespace)
        ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
        ET.register_namespace("cc", "http://creativecommons.org/ns#")
        for previous_title in svg.findall(f"{{{namespace}}}title"):
            svg.remove(previous_title)
        title = ET.Element(f"{{{namespace}}}title", {"id": "metric-title"})
        title.text = self.title
        desc = ET.Element(f"{{{namespace}}}desc", {"id": "metric-description"})
        desc.text = self.description
        svg.insert(0, title)
        svg.insert(1, desc)
        svg.set("role", "img")
        svg.set("aria-labelledby", "metric-title metric-description")
        assert not svg.findall(f".//{{{namespace}}}image")
        assert not svg.findall(f".//{{{namespace}}}script")
        tree.write(svg_path, encoding="utf-8", xml_declaration=True)
        if preview:
            # A prévia parte do PDF para dispensar dvipng na renderização TeX.
            subprocess.run(
                ["pdftoppm", "-png", "-singlefile", "-r", "160",
                 str(output / (self.name + ".pdf")), str(preview / self.name)],
                check=True,
            )
        plt.close(self.figure)


def pixel_example():
    truth = np.zeros((8, 10), dtype=bool)
    prediction = np.zeros_like(truth)
    truth[1:6, 1:7] = True
    prediction[2:7, 3:8] = True
    return prediction, truth


def component_example():
    truth = np.zeros((8, 15), dtype=bool)
    prediction = np.zeros_like(truth)
    truth[2:6, 1:5] = True
    prediction[2:6, 1:7] = True
    truth[2:6, 10:14] = True
    prediction[3:6, 11:14] = True
    return prediction, truth


def counts(prediction, truth):
    return {
        "tp": int((prediction & truth).sum()),
        "fp": int((prediction & ~truth).sum()),
        "fn": int((~prediction & truth).sum()),
        "tn": int((~prediction & ~truth).sum()),
    }


def load_and_check_benchmark():
    spec = importlib.util.spec_from_file_location("tcc_four_metrics", BENCHMARK)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Implementação das métricas não encontrada: {BENCHMARK}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    prediction, truth = pixel_example()
    n = counts(prediction, truth)
    assert n == {"tp": 16, "fp": 9, "fn": 14, "tn": 41}
    meter = module.FourMetricsMeter()
    meter.update(prediction[None], prediction[None], truth[None], np.ones_like(truth)[None])
    binary_metrics = meter.compute()
    assert binary_metrics["evaluated_pixels"] == truth.size
    for key, denominator in (
        ("iou", n["tp"] + n["fp"] + n["fn"]),
        ("recall", n["tp"] + n["fn"]),
        ("precision", n["tp"] + n["fp"]),
    ):
        assert np.isclose(binary_metrics[f"refined_{key}"], n["tp"] / denominator)

    prediction, truth = component_example()
    predicted_labels, count = ndimage.label(prediction)
    truth_labels, _ = ndimage.label(truth)
    components = []
    for index in range(1, count + 1):
        region = predicted_labels == index
        overlaps = np.bincount(truth_labels[region].ravel())
        overlaps[0] = 0
        matched = int(overlaps.argmax())
        area, reference_area = int(region.sum()), int((truth_labels == matched).sum())
        intersection = int((region & (truth_labels == matched)).sum())
        oc, uc = 1 - intersection / max(reference_area, 1), 1 - intersection / area
        tc = float(np.sqrt((oc**2 + uc**2) / 2))
        components.append(dict(i=index, j=matched, a=area, b=reference_area, intersection=intersection, oc=oc, uc=uc, tc=tc))
    assert [(x["a"], x["b"], x["intersection"]) for x in components] == [(24, 16, 16), (9, 16, 9)]
    gtc = sum(x["a"] * x["tc"] for x in components) / sum(x["a"] for x in components)
    actual_gtc, pred_count, truth_count, total_area = module.object_error(prediction, truth)
    assert np.isclose(gtc, actual_gtc)
    assert (pred_count, truth_count, total_area) == (2, 2, 33)
    return binary_metrics, components, gtc


def pixel_diagram(metric):
    prediction, truth = pixel_example()
    settings = {
        "iou": (
            "maskiou",
            "IoU",
            r"$P\cup G$",
            {"tp", "fp", "fn"},
            r"$\mathrm{IoU}=\frac{|P\cap G|}{|P\cup G|}$",
        ),
        "recall": (
            "recall",
            "Recall",
            r"$G$",
            {"tp", "fn"},
            r"$\mathrm{Recall}=\frac{|P\cap G|}{|G|}$",
        ),
        "precision": (
            "precision",
            "Precision",
            r"$P$",
            {"tp", "fp"},
            r"$\mathrm{Precision}=\frac{|P\cap G|}{|P|}$",
        ),
    }
    filename, title, denominator_label, active, formula = settings[metric]
    description = (
        f"Ilustração geral de {title} para máscaras binárias. "
        "À esquerda, predição P e referência G; ao centro, sua interseção; "
        "à direita, a área usada como denominador da fórmula. "
        "A predição tem contorno contínuo azul, a referência contorno tracejado ocre "
        "e a interseção preenchimento verde."
    )
    diagram = Diagram(filename, title, 495, description)
    positions = (40, 440, 840)
    labels = (r"$P,\;G$", r"$P\cap G$", denominator_label)
    for index, x in enumerate(positions):
        center = x + 160
        diagram.text(center, 33, labels[index], size=21, align="center")
        diagram.grid(
            prediction,
            truth,
            x,
            70,
            32,
            active=None if index == 0 else ({"tp"} if index == 1 else active),
            outlines=index == 0,
        )
    diagram.mask_legend(370)
    diagram.text(600, 447, formula, size=27, align="center")
    return diagram


def boundary_example():
    truth = np.zeros((17, 21), dtype=bool)
    prediction = np.zeros_like(truth)
    truth[3:13, 3:16] = True
    prediction[4:14, 5:18] = True

    def band(mask):
        neighborhood = np.ones((3, 3), dtype=bool)
        contour = mask & ~ndimage.binary_erosion(mask, structure=neighborhood)
        return ndimage.binary_dilation(contour, structure=neighborhood, iterations=2)

    return prediction, truth, band(prediction), band(truth)


def boundary_diagram():
    prediction, truth, pred_band, truth_band = boundary_example()
    diagram = Diagram(
        "boundaryiou", "Boundary IoU", 938,
        "Exemplo sintético da Boundary IoU usada no TCC, inspirado na Figura 5 de Cheng et al. "
        "Acima, cada máscara aparece separadamente com sua faixa de dois pixels em torno do "
        "contorno. Abaixo, o verde destaca a interseção, e a união inclui também as áreas "
        "exclusivas de cada faixa, em azul hachurado e ocre pontilhado.",
    )
    empty = np.zeros_like(truth)
    cell = 19
    panel_width = truth.shape[1] * cell
    panels = (
        (325, 62, r"Predição $P$ e faixa $B_2(P)$", (pred_band, empty), (prediction, empty), None),
        (875, 62, r"Referência $G$ e faixa $B_2(G)$", (empty, truth_band), (empty, truth), None),
        (325, 450, r"Interseção $B_2(P)\cap B_2(G)$", (pred_band, truth_band), (empty, empty), {"tp"}),
        (875, 450, r"União $B_2(P)\cup B_2(G)$", (pred_band, truth_band), (empty, empty), None),
    )
    for center, y, label, bands, masks, active in panels:
        diagram.text(center, y - 30, label, size=20, align="center")
        diagram.grid(
            *bands, center - panel_width / 2, y, cell,
            active=active, outline_masks=masks,
        )

    diagram.legend(145, 807, "fp", "Só na faixa de $P$", size=16)
    diagram.legend(490, 807, "fn", "Só na faixa de $G$", size=16)
    diagram.legend(835, 807, "tp", "Nas duas faixas", size=16)
    diagram.text(
        600, 880, r"$\mathrm{BIoU}=\frac{|B_2(P)\cap B_2(G)|}{|B_2(P)\cup B_2(G)|}$",
        size=26, align="center",
    )
    return diagram


def gtc_diagram():
    prediction, truth = component_example()
    description = (
        "Ilustração geral da GTC normalizada. Dois componentes preditos e suas referências "
        "associadas ilustram excesso e omissão de área. As fórmulas mostram os erros OC e UC, "
        "sua combinação TC com fator 1/2 e a média ponderada pela área predita. "
        "P indica predição e G indica referência associada."
    )
    diagram = Diagram("gtc", "GTC", 555, description)
    diagram.grid(prediction, truth, 40, 75, 30)
    diagram.text(160, 345, r"$P_1\leftrightarrow G_1$", size=20, align="center")
    diagram.text(400, 345, r"$P_2\leftrightarrow G_2$", size=20, align="center")
    diagram.text(850, 87, r"$OC_i=1-\frac{|P_i\cap G_i|}{\max(|G_i|,1)}$", size=24, align="center", max_width=620)
    diagram.text(850, 190, r"$UC_i=1-\frac{|P_i\cap G_i|}{|P_i|}$", size=24, align="center", max_width=620)
    diagram.text(850, 296, r"$TC_i=\sqrt{\frac{OC_i^2+UC_i^2}{2}}$", size=25, align="center", max_width=620)
    diagram.mask_legend(398)
    diagram.text(600, 487, r"$\mathrm{GTC}=\frac{\sum_i |P_i|TC_i}{\sum_i |P_i|}$", size=27, align="center")
    return diagram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    parser.add_argument("--preview-dir", type=Path, help="PNG de inspeção, fora dos artefatos vetoriais")
    parser.add_argument("--boundary-iou-only", action="store_true", help="Gera apenas a Boundary IoU")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
    if args.boundary_iou_only:
        boundary_diagram().save(args.output_dir, args.preview_dir)
        print("Gerados: boundaryiou.svg e boundaryiou.pdf")
        return
    binary_metrics, components, gtc = load_and_check_benchmark()
    diagrams = [
        pixel_diagram("iou"),
        gtc_diagram(),
        pixel_diagram("recall"),
        pixel_diagram("precision"),
        boundary_diagram(),
    ]
    for diagram in diagrams:
        diagram.save(args.output_dir, args.preview_dir)
        print(f"Gerados: {diagram.name}.svg e {diagram.name}.pdf")
    print("Contagens verificadas: TP=16, FP=9, FN=14, TN=41.")
    print("IoU=" + decimal(binary_metrics["refined_iou"], 10))
    print("Recall=" + decimal(binary_metrics["refined_recall"], 10))
    print("Precision=" + decimal(binary_metrics["refined_precision"], 10))
    print("GTC=" + decimal(gtc, 10))


if __name__ == "__main__":
    main()
