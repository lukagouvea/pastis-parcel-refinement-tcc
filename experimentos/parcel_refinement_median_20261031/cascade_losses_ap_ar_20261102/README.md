# CascadePSP — losses selecionadas por AP/AR

Candidatos confirmados: 4/16. Épocas escolhidas em 64 patches, losses comparadas em 482, mesmo orçamento original de três épocas. Sem teste ou treinamento completo novo.

| Entrada | Loss | Época | AP50 (%) | AR50 (%) | Média AP/AR (%) | IoU (%) | Boundary IoU (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10bands | bce_dice | 1 | 33.030 | 41.670 | 37.350 | 70.882 | 73.544 |
| 10bands | dice | 3 | 30.434 | 42.730 | 36.582 | 71.208 | 73.925 |
| rgb | native | 2 | 32.222 | 41.391 | 36.807 | 71.212 | 73.491 |
| rgb | dice | 3 | 30.475 | 42.136 | 36.305 | 71.038 | 73.676 |

HRNet coarse: AP50 34.373%, AR50 42.554%.
