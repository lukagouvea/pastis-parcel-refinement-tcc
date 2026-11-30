# CascadePSP — triagem de losses

Validação completa; nenhum teste usado na seleção.

| Entrada | Loss | Época selecionada | IoU (%) | Boundary IoU (%) | AP50 (%) | AR50 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10bands | bce_edge | 3 | 71.227 | 74.245 | 32.365 | 41.128 |
| 10bands | bce_boundary_dice | 3 | 71.321 | 74.053 | 32.772 | 41.550 |
| 10bands | dice | 3 | 71.208 | 73.925 | 30.434 | 42.730 |
| 10bands | bce_tanimoto | 3 | 71.181 | 73.396 | 31.754 | 40.243 |
| 10bands | native | 3 | 71.276 | 73.284 | 31.378 | 39.928 |
| 10bands | bce_dice | 1 | 70.882 | 73.544 | 33.030 | 41.670 |
| 10bands | bce | 3 | 71.101 | 73.105 | 30.995 | 39.405 |
| 10bands | bce_boundary | 3 | 71.095 | 73.081 | 31.084 | 39.412 |
| rgb | bce_edge | 3 | 71.201 | 74.276 | 32.271 | 41.268 |
| rgb | bce_boundary_dice | 3 | 71.302 | 74.116 | 32.710 | 41.803 |
| rgb | dice | 3 | 71.038 | 73.676 | 30.475 | 42.136 |
| rgb | native | 2 | 71.212 | 73.491 | 32.222 | 41.391 |
| rgb | bce_tanimoto | 3 | 71.141 | 73.413 | 31.769 | 40.489 |
| rgb | bce_dice | 3 | 71.152 | 73.349 | 31.875 | 40.654 |
| rgb | bce | 3 | 71.104 | 73.243 | 31.125 | 39.676 |
| rgb | bce_boundary | 3 | 71.105 | 73.216 | 31.076 | 39.626 |

Selecionados para treinamento completo: 10bands_bce_edge, rgb_bce_edge.
