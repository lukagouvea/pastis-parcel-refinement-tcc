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

## O que ocorreu durante o ajuste

Todos os quatro casos executaram3épocas e pararam por early stopping; nenhum checkpoint ajustado passou pelos critérios de seleção. A época0 foi preservada. A campanha terminou em10/11/2026 às12h15 BRT, em1h10. Não houve nova inferência no fold5: o teste já existente do baseline foi reutilizado.

A tabela abaixo mostra, como diagnóstico posterior, a época com menos erros novos dentro de cada treino. Ela não altera a seleção nem usa o teste.

| Caso | Época | Corrigidos val4 | Correções retidas (%) | Novos erros val4 | IoU (%) | Boundary IoU (%) | AP50 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0 | 168798 | 100.00 | 121941 | 70.798 | 73.474 | 34.242 |
| control | 2 | 186447 | 110.46 | 142834 | 70.595 | 73.368 | 34.268 |
| preserve_025 | 2 | 43504 | 25.77 | 26991 | 70.401 | 73.708 | 32.638 |
| preserve_05 | 2 | 22479 | 13.32 | 13272 | 70.235 | 73.665 | 32.158 |
| preserve_1 | 3 | 13310 | 7.89 | 7233 | 70.126 | 73.647 | 31.710 |

As penalizações reduziram os erros novos, porém também eliminaram grande parte das correções úteis. Com peso1, erros novos caíram de121.941para7.233, mas correções caíram de168.798para13.310: apenas7,89%retidas, abaixo do mínimo90%. A IoU e o AP também pioraram. Isso caracteriza comportamento excessivamente conservador neste piloto, sem ganho sob as condições predefinidas. A continuação controle também não melhorou o baseline.

Foram235testes CPU aprovados, revisão independente e preflight GPU com controle BCE exato e atualizações finitas. Os selos do resumo/relatório final foram conferidos. O uso do OOF existente e a dependência indireta do fold5 permanecem registrados.
