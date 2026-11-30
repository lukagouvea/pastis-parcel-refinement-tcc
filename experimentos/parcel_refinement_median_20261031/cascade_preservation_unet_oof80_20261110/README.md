# CascadePSP: preservação dos pixels originalmente corretos

Seleção somente no fold4: minimizar novos erros, retendo>=90%das correções úteis e sem regressão em IoU,BoundaryIoU,AP próprios. OOF existente80/20, dez bandas; dependência indireta do fold5 registrada.

| Caso | Peso | Época | Corrigidos val4 | Novos erros val4 | IoU (%) | Boundary IoU (%) | AP50 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 0.0 | 0 | 168798 | 121941 | 70.798 | 73.474 | 34.242 |
| preserve_025 | 0.25 | 0 | 168798 | 121941 | 70.798 | 73.474 | 34.242 |
| preserve_05 | 0.5 | 0 | 168798 | 121941 | 70.798 | 73.474 | 34.242 |
| preserve_1 | 1.0 | 0 | 168798 | 121941 | 70.798 | 73.474 | 34.242 |

Selecionado: **baseline**, época0. Nenhum candidato superou o baseline sob as restrições; o teste anterior foi reutilizado.

| Resultado fold5 | Corrigidos | Novos erros | Alterados | IoU (%) | Boundary IoU (%) | AP50 próprio (%) | AR50 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline80/20 | 172446 | 131823 | 304269 | 71.904 | 72.752 | 35.552 | 43.272 |
| Selecionado | 172446 | 131823 | 304269 | 71.904 | 72.752 | 35.552 | 43.272 |

AP50 auxiliar com confiança U-Net2D: 34.814%. Nenhuma mistura foi escolhida pelo teste.
