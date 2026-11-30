# Cascade 80/20 BCE+Edge: validação cruzada

Cinco divisões oficiais. Split1 reaproveitado; quatro pré-treinos sintéticos independentes de60épocas, seguidos de ajuste80/20. OOF existente reutilizado: dependências indiretas dos folds de teste permanecem; não é validação externa independente.

| Produtor | Métrica (%) | Antes, média ± DP | Depois, média ± DP | Ganho pareado (p.p.) |
|---|---|---:|---:|---:|
| hrnet | iou | 71.499 ± 0.315 | 71.345 ± 0.539 | -0.154 ± 0.382 |
| hrnet | boundary_iou | 73.525 ± 0.461 | 74.174 ± 0.436 | 0.649 ± 0.194 |
| hrnet | precision | 80.374 ± 1.827 | 81.651 ± 1.550 | 1.276 ± 0.612 |
| hrnet | recall | 86.692 ± 1.895 | 85.028 ± 2.052 | -1.664 ± 0.957 |
| hrnet | ap | 34.740 ± 1.678 | 35.530 ± 1.287 | 0.790 ± 0.774 |
| hrnet | ar | 43.310 ± 1.728 | 44.574 ± 1.319 | 1.264 ± 0.571 |
| unet2d | iou | 70.665 ± 0.483 | 70.796 ± 0.671 | 0.132 ± 0.229 |
| unet2d | boundary_iou | 73.174 ± 0.237 | 73.975 ± 0.277 | 0.801 ± 0.191 |
| unet2d | precision | 79.842 ± 1.232 | 81.580 ± 1.145 | 1.738 ± 0.783 |
| unet2d | recall | 86.049 ± 1.654 | 84.306 ± 1.867 | -1.743 ± 1.163 |
| unet2d | ap | 31.314 ± 1.321 | 33.916 ± 1.107 | 2.602 ± 0.588 |
| unet2d | ar | 39.288 ± 1.389 | 42.522 ± 1.128 | 3.234 ± 0.558 |

AP50 com confiança própria. Médias e desvios entre folds; resultados brutos, confiança auxiliar e alterações de pixels disponíveis em summary.json.
