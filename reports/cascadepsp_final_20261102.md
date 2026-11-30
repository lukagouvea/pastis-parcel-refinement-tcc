# CascadePSP RGB e dez bandas — resultados finais

Campanha concluída em01/11/2026 às23h29 BRT, cerca de2h12. Foram16 candidatos de3épocas, seguidos de dois treinamentos completos e testes independentes da seleção. Mesma coarse HRNet OOF mediana e RGB/dez bandas da mediana temporal.

Seleção exclusivamente por validação: média de IoU e Boundary IoU. BCE + Edge foi selecionada em ambas as entradas. A loss de borda é L1 balanceada entre contornos internos, combinada com BCE.

| Entrada | Loss | Melhor época | Última época |
| --- | --- | ---: | ---: |
| 10bands | BCE + Edge | 17 | 23 |
| rgb | BCE + Edge | 9 | 15 |

Early stopping: seis épocas sem ganho no critério combinado. Ambos os modelos completos reiniciaram nos pesos pré-treinados originais, com todos os parâmetros treináveis.

## Teste —496patches

Todos os valores abaixo são porcentagens, exceto GTC (escala0–1, menor é melhor). Crop=1, background/margem=0; void19 excluído das métricas.

| Modelo | IoU | Recall | Precision | AP50 | AR50 | Boundary IoU | GTC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HRNet coarse | 72.014 | 85.750 | 81.804 | 37.036 | 45.477 | 73.513 | 0.290802 |
| CascadePSP RGB | 71.558 | 84.199 | 82.658 | 35.640 | 45.350 | 73.602 | 0.290803 |
| CascadePSP 10 bandas | 71.541 | 84.004 | 82.824 | 35.243 | 44.111 | 73.845 | 0.289232 |

| Modelo | AP50 small | AR50 small | AP50 medium | AR50 medium |
| --- | ---: | ---: | ---: | ---: |
| HRNet coarse | 36.147 | 44.595 | 17.529 | 18.582 |
| CascadePSP RGB | 34.812 | 44.613 | 16.553 | 17.893 |
| CascadePSP 10 bandas | 34.286 | 43.231 | 16.879 | 18.313 |

AP/AR são AP50/AR50 do protocolo histórico, não COCO AP50:95. Small:1–1.024pixels; medium:1.025–9.216pixels, após remover void.

## Interpretação

Não houve melhora de IoU ou AP sobre a HRNet coarse. RGB reduziu IoU em0,456ponto percentual e AP em1,396; dez bandas reduziu IoU em0,473ponto e AP em1,793. Precision subiu, mas Recall caiu. O ganho de Boundary IoU foi0,090ponto noRGB e0,332ponto emdez bandas; GTC ficou praticamente igual noRGB e caiu ligeiramente emdez bandas. RGB foi ligeiramente maior emIoU/AP/AR, mas esta única divisão/seed não estabelece superioridade geral.

No teste, RGB alterou2,286%dos pixels válidos e dez bandas3,445%. Com as mesmas máscaras refinadas e escores coarse, AP50 seria36,367%noRGB e35,409%em10bandas: parte da queda deAP permanece mesmo trocando as confianças.

## Triagem — validação completa, sem usar teste

| Entrada | Loss | Época | IoU (%) | Boundary IoU (%) | AP50 (%) | AR50 (%) |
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

## Integridade e I/O

As duas auditorias de teste são válidas e cobrem496máscaras/probabilidades. O controlador de staging terminou, e todas as sete entradas redirecionadas foram arquivadas com hashes. Os modelos/resultados preservaram a configuração científica.

Exemplos observados: tempo fora de treino/avaliação foi45,7s noRGB/BCE e123,1s no10bandas/BCE semstaging, contra6,9s no10bandas/BCE+Tanimoto e7,2s no10bandas/BCE+BoundaryDice comstaging. São candidatos distintos, portanto não constituem benchmark causal controlado do ganho total.

Fonte dos resultados: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascadepsp_losses_20261101/final_results.json`. Seleção: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascadepsp_losses_20261101/selection.json`. Fontes, configurações, checkpoints e auditorias permanecem na campanha.
