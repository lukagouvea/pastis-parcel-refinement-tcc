# CascadePSP — losses selecionadas por AP/AR

Candidatos confirmados: 16/16. Épocas escolhidas em 64 patches, losses comparadas em 482, mesmo orçamento original de três épocas. Sem teste ou treinamento completo novo.

| Entrada | Loss | Época | AP50 (%) | AR50 (%) | Média AP/AR (%) | IoU (%) | Boundary IoU (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10bands | bce_edge | 2 | 33.124 | 41.896 | 37.510 | 71.152 | 74.062 |
| 10bands | bce_dice | 1 | 33.012 | 41.642 | 37.327 | 70.894 | 73.545 |
| 10bands | bce_boundary_dice | 3 | 32.860 | 41.656 | 37.258 | 71.322 | 74.051 |
| 10bands | bce_boundary | 1 | 32.967 | 41.476 | 37.221 | 70.737 | 73.426 |
| 10bands | bce_tanimoto | 2 | 32.532 | 40.901 | 36.716 | 70.902 | 73.359 |
| 10bands | native | 2 | 31.984 | 40.791 | 36.388 | 71.235 | 73.444 |
| 10bands | bce | 2 | 32.270 | 40.416 | 36.343 | 70.845 | 73.214 |
| 10bands | dice | 3 | 29.827 | 41.545 | 35.686 | 71.121 | 73.553 |
| rgb | bce_edge | 2 | 33.194 | 42.282 | 37.738 | 71.127 | 74.151 |
| rgb | bce_boundary_dice | 2 | 33.042 | 42.217 | 37.629 | 71.196 | 74.011 |
| rgb | bce_dice | 1 | 32.853 | 41.861 | 37.357 | 70.779 | 73.579 |
| rgb | bce_tanimoto | 1 | 32.813 | 41.711 | 37.262 | 70.764 | 73.492 |
| rgb | bce_boundary | 1 | 32.505 | 41.324 | 36.914 | 70.545 | 73.359 |
| rgb | native | 2 | 32.220 | 41.389 | 36.804 | 71.206 | 73.498 |
| rgb | bce | 2 | 32.118 | 40.719 | 36.419 | 70.905 | 73.358 |
| rgb | dice | 3 | 30.375 | 42.451 | 36.413 | 71.153 | 73.846 |

HRNet coarse: AP50 34.373%, AR50 42.554%.

Vencedores por entrada: rgb_bce_edge, 10bands_bce_edge.
