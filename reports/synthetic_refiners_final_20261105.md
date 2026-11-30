# Resultado final: SegRefiner e CascadePSP sintéticos

As duas campanhas concluíram em 05/11/2026. SegRefiner: 12/12 candidatos, término 01h11 BRT, duração 13h47. CascadePSP: 10/10, término 08h28 BRT, duração de execução 7h16 após a espera. Todos os candidatos treinaram três épocas; a época indicada abaixo é a do checkpoint selecionado.

Validação completa: 482 patches do fold 4. Treino: folds 1–3. Nenhuma avaliação nova do fold 5. O ranking usa AP50 da máscara refinada com confiança HRNet; scores próprios também são apresentados. São resultados exploratórios de uma seed e uma divisão geográfica.

## Comparação principal

| Configuração | Época selecionada | AP50 score HRNet (%) | AP50 próprio (%) | IoU (%) | Boundary IoU (%) | AR50 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HRNet coarse | — | 34.373 | 34.373 | 71.393 | 74.179 | 42.554 |
| SegRefiner dez bandas, AdamW 3e-6 | 1 | 34.784 | 31.681 | 71.408 | 74.162 | 43.256 |
| Cascade RGB, 4 coarses | 2 | 34.759 | 32.070 | 71.277 | 74.163 | 43.201 |
| Cascade dez bandas, 16 coarses | 1 | 34.725 | 32.290 | 71.144 | 74.169 | 43.118 |

O melhor SegRefiner acrescentou 0.411 p.p. de AP50 sobre a coarse e 0.015 p.p. de IoU. O melhor Cascade acrescentou 0.386 p.p. de AP50 e perdeu 0.116 p.p. de IoU.

## SegRefiner: canais, LR e otimizador

| Entrada | Otimizador | LR | Melhor época | AP50 HRNet (%) | IoU (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 10 canais | adamw | 3e-06 | 1 | 34.784 | 71.408 |
| 3 canais | adamw | 3e-05 | 2 | 34.764 | 71.388 |
| 10 canais | adamw | 3e-05 | 2 | 34.761 | 71.384 |
| 3 canais | sgd | 0.001 | 1 | 34.750 | 71.415 |
| 10 canais | sgd | 0.01 | 2 | 34.706 | 71.398 |
| 3 canais | sgd | 0.01 | 2 | 34.694 | 71.399 |
| 10 canais | sgd | 0.003 | 1 | 34.668 | 71.400 |
| 3 canais | sgd | 0.003 | 1 | 34.654 | 71.401 |
| 3 canais | adamw | 3e-06 | 3 | 34.648 | 71.399 |
| 3 canais | adamw | 1e-05 | 3 | 34.641 | 71.398 |
| 10 canais | adamw | 1e-05 | 3 | 34.640 | 71.397 |
| 10 canais | sgd | 0.001 | 3 | 34.607 | 71.398 |

O melhor ponto foi dez bandas/AdamW/3e-6, selecionado na época 1. Seu AP50 ficou apenas 0.040 p.p. acima da referência sintética RGB anterior com score HRNet. Não houve benefício consistente de dez bandas em todas as combinações de LR/otimizador.

## CascadePSP: quantidade de máscaras

Todos os candidatos receberam 16 exposições por patch/época, 23.280 apresentações por época e 17.460 batches previstos nas três épocas. Os pools menores foram repetidos uniformemente; o controle OOF também recebeu esse orçamento.

| Coarses por patch/época | AP50 RGB (%) | AP50 dez bandas (%) | IoU RGB (%) | IoU dez bandas (%) |
| --- | ---: | ---: | ---: | ---: |
| OOF real, controle | 32.038 | 31.645 | 69.757 | 70.366 |
| 1 | 34.445 | 34.435 | 71.321 | 71.364 |
| 4 | 34.759 | 34.604 | 71.277 | 71.316 |
| 8 | 34.656 | 34.573 | 71.278 | 71.216 |
| 16 | 34.666 | 34.725 | 71.335 | 71.144 |

RGB teve melhor AP50 com 4 coarses; dez bandas, com 16. Não houve melhora monotônica com o número de máscaras, nem vantagem universal de dez bandas. Todos os candidatos Cascade desta grade ficaram abaixo da coarse em IoU, apesar dos pequenos ganhos de AP50 dos sintéticos com confiança HRNet.

Foram registrados 174,595 updates efetivos e 5 passos AMP pulados nos dez candidatos, de 174.600 batches previstos. Cada candidato teve zero ou um passo pulado.

Os controles OOF ficaram piores em IoU e AP50 híbrido. O sintético melhorou AP50 híbrido em 2,720 p.p. no RGB e 3,080 p.p. nas dez bandas em relação aos respectivos controles. Isso não significa superioridade em todas as métricas: os controles tiveram GTC menor e confiança própria diferente; as métricas completas estão no JSON.

## Diferenças pareadas e limites

Bootstrap de 5.000 reamostragens pareadas dos mesmos 482 patches, seed 42. Intervalos exploratórios, sem corrigir dependência espacial nem seleção entre configurações.

| Comparação A − B | Diferença AP50 (p.p.) | Intervalo 95% (p.p.) |
| --- | ---: | ---: |
| seg_best − cascade_rgb_best | +0.025 | [-0.285, +0.326] |
| seg_best − seg_rgb_best | +0.020 | [-0.202, +0.240] |
| cascade_rgb_best − cascade_rgb_control | +2.720 | [+2.125, +3.383] |
| cascade_ten_best − cascade_ten_control | +3.080 | [+2.512, +3.731] |

A diferença entre os melhores SegRefiner e Cascade é de apenas 0,025 p.p. de AP50; o intervalo pareado inclui zero. Não há base para afirmar uma superioridade robusta de uma família nesta rodada. A geometria do SegRefiner ficou mais próxima da coarse, enquanto o Cascade melhorou a métrica por objetos com algum custo em pixels.

Os scores próprios dos refinadores continuam abaixo do AP50 da HRNet. O ganho reportado é da variante que usa confiança HRNet, não do refinador isolado. A diferença entre os melhores canais também é muito pequena em relação à variabilidade entre patches.

Os selos de resumo/configuração e as auditorias de 482 saídas foram conferidos nos 22 candidatos. As filas concluíram todas as etapas; os preflights GPU passaram. Não foram iniciados novos treinamentos nesta análise.

## Referências de artefatos

- `runs/segrefiner_synthetic_search_20261104/{summary,pipeline_status}.json` e diretórios individuais.
- `runs/cascade_synthetic_counts_20261104/{summary,pipeline_status,controller_status}.json` e `trials/`.
- Dados consolidados, métricas completas, atualizações e diferenças pareadas: `reports/synthetic_refiners_final_20261105.json`.
