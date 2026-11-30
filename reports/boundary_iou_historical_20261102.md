# Boundary IoU — experimentos históricos PASTIS

Calculado em02/11/2026 a partir das predições de teste salvas, sem novo treino ou inferência. O relatório consolidado anterior registrava IoU/GTC/Recall/Precision, sem Boundary IoU agregado.

## Protocolo

Milho(classe3)positivo; demais rótulos, incluindo19, negativos. Todos os pixels são avaliados. Coorte de cada produtor: patches de teste com milho na coarse, sem filtragem pelo GT. Threshold de probabilidade >0,5, como no benchmark histórico. Tolerância2pixels: contorno interno por erosão3×3 e banda por dilatação3×3 de duas iterações. Somar interseção/união das bandas por fold, depois média e DP amostral entre folds.

Os43controles de IoU coarse/refinada reproduziram os valores históricos com diferença menor que1e-12. Identificadores, alvos e máscaras coarse coincidem entre refinadores no mesmo produtor/fold. As fontes e hashes estão noJSON adjacente.

## Comparação pareada entre todos os refinadores

U-TAE dispõe de testes SegRefiner somente nos folds1–3; por isso usar os mesmos três folds para todos os métodos nessa linha. U-Net3D e U-Net2D usam cinco folds. Valores em porcentagem, média ± DP amostral.

| Origem coarse | Folds | Coarse | SegRefiner | CascadePSP RGB | CascadePSP10bandas |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-TAE | 3 | 69.13 ± 2.10 | 70.15 ± 2.17 | 67.69 ± 0.81 | 67.64 ± 0.78 |
| U-Net 3D | 5 | 67.22 ± 1.65 | 68.29 ± 1.41 | 66.92 ± 1.03 | 67.42 ± 1.15 |
| U-Net 2D | 5 | 44.67 ± 1.27 | 47.83 ± 1.08 | 48.10 ± 1.48 | 49.84 ± 1.45 |

## Cinco folds para coarse e CascadePSP

| Origem coarse | Coarse | CascadePSP RGB | CascadePSP10bandas |
| --- | ---: | ---: | ---: |
| U-TAE | 69.84 ± 2.12 | 67.70 ± 1.54 | 68.34 ± 1.69 |
| U-Net 3D | 67.22 ± 1.65 | 66.92 ± 1.03 | 67.42 ± 1.15 |
| U-Net 2D | 44.67 ± 1.27 | 48.10 ± 1.48 | 49.84 ± 1.45 |

CascadePSP RGB e dez bandas foram ajustados nas coarses U-Net2D; aplicação emU-TAE eU-Net3D é transferência sem fine-tuning adicional. SegRefiner tem ajuste por produtor, com apenas três testes concluídos noU-TAE.

Ganhos médios pareados: U-Net2D +3,16p.p. SegRefiner, +3,43p.p. CascadeRGB e+5,17p.p. Cascade10. U-Net3D: +1,08p.p. SegRefiner, −0,30p.p. RGB e+0,21p.p. dez bandas. U-TAE nos três folds: +1,02p.p. SegRefiner, −1,44p.p. RGB e−1,49p.p. dez bandas.

Os números descrevem milho/resto e a coorte histórica. O experimento recente HRNet/CascadePSP usa todas as parcelas, margem artificial, void excluído e um split fixo; os valores absolutos não são uma comparação direta de modelos no mesmo problema.
