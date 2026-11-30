# SegRefiner — comparação de losses em 01/11/2026

Sete variantes concluídas. Três épocas por variante, 1.455 patches de treino, checkpoint escolhido em 64 patches fixos e confirmado nos mesmos 482 patches de validação. Uma seed; encoder congelado. Void excluído e margem como background. Resultados de validação, sem avaliação de teste. AP/AR são AP50/AR50 do protocolo histórico, não COCO AP50:95.

| Variante | Época | IoU (%) | Recall (%) | Precision (%) | AP50 (%) | AR50 (%) | Boundary IoU (%) | GTC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HRNet coarse | — | 71.393 | 87.151 | 79.792 | 34.373 | 42.554 | 74.179 | 0.304226 |
| BCE | 2 | 71.370 | 87.183 | 79.736 | 30.976 | 42.488 | 74.032 | 0.304212 |
| BCE + Tanimoto | 2 | 71.372 | 87.182 | 79.740 | 30.797 | 42.464 | 74.026 | 0.304411 |
| Dice | 2 | 71.352 | 86.929 | 79.928 | 28.735 | 42.541 | 73.898 | 0.301130 |
| BCE + Dice | 2 | 71.370 | 87.170 | 79.747 | 30.492 | 42.391 | 74.031 | 0.304187 |
| BCE + Boundary (distância) | 1 | 71.370 | 87.084 | 79.819 | 30.863 | 42.492 | 74.019 | 0.303105 |
| BCE + Boundary Dice | 2 | 71.362 | 87.155 | 79.750 | 29.869 | 42.432 | 74.014 | 0.304254 |
| BCE + Edge | 2 | 71.337 | 87.167 | 79.708 | 28.930 | 42.134 | 74.066 | 0.304755 |

| Variante | AP50 small (%) | AR50 small (%) | AP50 medium (%) | AR50 medium (%) |
| --- | ---: | ---: | ---: | ---: |
| HRNet coarse | 33.820 | 41.688 | 16.585 | 18.219 |
| BCE | 30.529 | 41.639 | 16.193 | 18.095 |
| BCE + Tanimoto | 30.336 | 41.616 | 16.055 | 17.887 |
| Dice | 28.066 | 41.668 | 16.304 | 18.233 |
| BCE + Dice | 30.007 | 41.532 | 15.856 | 17.887 |
| BCE + Boundary (distância) | 30.359 | 41.609 | 16.328 | 18.095 |
| BCE + Boundary Dice | 29.266 | 41.549 | 16.046 | 18.095 |
| BCE + Edge | 28.301 | 41.247 | 16.227 | 18.095 |

Small: 1–1.024 pixels; medium: 1.025–9.216 pixels. Filtragem independente dos componentes previstos e de referência, após remover void.

Nenhuma variante superou a coarse em IoU, AP50 all ou Boundary IoU. O controle BCE reproduziu exatamente as métricas da variante sem textura da triagem anterior. Os refinamentos alteraram entre 0,096% e 0,246% dos pixels válidos.

Diagnóstico: Dice pura teve AP50 de 28,735% com a confiança nativa do SegRefiner; nas mesmas máscaras, usando os escores coarse, o AP50 foi 34,423%, contra 34,373% da coarse. Isso sugere efeito dominante da ordenação das confianças na queda de AP, sem estabelecer causalidade sobre o treinamento nem ganho relevante de geometria.

A variação de AR50 medium da Dice foi de 18,219% para 18,233% (+0,014 ponto percentual); não constitui evidência de ganho robusto. As diferenças de IoU são pequenas, e três épocas não descartam efeitos de mais adaptação.

A fila Dice/contornos terminou às 18:36:38 BRT; as duas filas e o preflight consumiram cerca de 2h26 desde 16:10:54 BRT. Nenhum treino longo foi iniciado automaticamente.

Fontes:
- `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_tanimoto_pilot_20261101/summary.json`
- `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_delineation_pilot_20261101/summary.json`
