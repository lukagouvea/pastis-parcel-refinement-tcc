# Cascade com coarses reais e sintéticas

Comparação de BCE, Generalized Dice binária e BCE + Edge. Treino nos folds 1–3, validação no 4 e teste no 5, com dez bandas.
A mistura usa 80% reais, sorteadas igualmente entre HRNet e U-Net2D, e 20% sintéticas fortes. A BCE de referência é o experimento anterior.
A validação seleciona um checkpoint por loss pela média de IoU e Boundary IoU dos dois produtores. Os testes avaliam todos os casos.
Os datasets OOF existentes têm dependência indireta do fold 5, conforme a reutilização solicitada pelo usuário.

| Coarse | Modelo | Época | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 (%) | AR50 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| hrnet | original | — | 72.014 | 73.513 | 81.804 | 85.750 | 37.036 | 45.477 |
| hrnet | bce | 2 | 72.231 | 72.976 | 83.007 | 84.766 | 36.935 | 44.925 |
| hrnet | gdl | 3 | 72.151 | 73.649 | 82.468 | 85.223 | 34.559 | 46.397 |
| hrnet | bce_edge | 2 | 72.162 | 74.011 | 82.298 | 85.420 | 37.693 | 46.582 |
| unet2d | original | — | 71.317 | 73.020 | 80.890 | 85.768 | 33.336 | 41.420 |
| unet2d | bce | 2 | 71.769 | 72.725 | 82.692 | 84.455 | 35.369 | 43.161 |
| unet2d | gdl | 3 | 71.607 | 73.261 | 82.149 | 84.803 | 32.444 | 44.054 |
| unet2d | bce_edge | 2 | 71.654 | 73.692 | 82.022 | 85.004 | 35.745 | 44.419 |

AP50 refinado usa confiança própria. Os JSONs incluem a comparação com confiança fixa do produtor.

| Coarse | Loss | Pixels alterados | Corrigidos | Erros novos | Saldo |
|---|---|---:|---:|---:|---:|
| hrnet | bce | 284831 | 153142 | 131689 | 21453 |
| hrnet | gdl | 221722 | 117109 | 104613 | 12496 |
| hrnet | bce_edge | 248767 | 129787 | 118980 | 10807 |
| unet2d | bce | 305701 | 171401 | 134300 | 37101 |
| unet2d | gdl | 237021 | 131183 | 105838 | 25345 |
| unet2d | bce_edge | 275724 | 150493 | 125231 | 25262 |
