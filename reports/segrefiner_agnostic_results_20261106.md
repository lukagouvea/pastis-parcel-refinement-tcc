# SegRefiner agnóstico: resultados finais

Concluído em 06/11/2026 às 20h52 BRT. Configuração: dez bandas, quatro coarses sintéticas por patch de treino; folds 1–3 para treino, fold 4 com coarses sintéticas fixas para validação e seleção. Teste final: 496 patches do fold 5 com coarses reais HRNet. O encoder permaneceu congelado em ambos os casos.

O early stopping terminou na época 15, selecionando os pesos da época 9, em 4h24. O treino prolongado completou 60 épocas em 16h42. Seu melhor checkpoint na validação sintética foi a época 29, avaliado como resultado auxiliar. A execução completa, incluindo preflight e teste, levou 21h28.

Treino e seleção exclusivamente com coarses sintéticas. Teste comum: fold5 com coarses reais HRNet. AP próprio é primário; AP com confiança HRNet é auxiliar, sem seleção no teste.

| Modelo | Época dos pesos | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 próprio (%) | AR50 (%) | AP50 HRNet auxiliar (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HRNet | referência | 72.014 | 73.513 | 81.804 | 85.750 | 37.036 | 45.477 | 37.036 |
| early_best | 9 | 72.017 | 73.448 | 81.802 | 85.757 | 34.311 | 45.824 | 37.300 |
| long_last | 60 | 72.017 | 73.459 | 81.812 | 85.746 | 34.137 | 45.820 | 37.304 |
| long_best | 29 | 72.017 | 73.458 | 81.811 | 85.746 | 34.152 | 45.816 | 37.308 |

## Interpretação

Treinar por 60 épocas não trouxe ganho prático no teste real nesta configuração. A média de IoU e Boundary IoU na melhor validação sintética passou de 82,764% para 82,899% (+0,135 ponto percentual), mas o ganho não se transferiu para a geometria das coarses HRNet.

A IoU de teste aumentou apenas cerca de 0,003 ponto percentual sobre a HRNet em ambos os casos. Boundary IoU caiu levemente. Os refinadores alteraram somente 0,069% e 0,061% dos pixels válidos, respectivamente, mantendo quase toda a máscara de entrada.

O AP50 com a confiança própria caiu de 37,036% da HRNet para 34,311% no early stopping e 34,137% na época 60. Ao conservar a confiança HRNet nas máscaras refinadas, o AP50 ficou em 37,300% e 37,304%: ganho pequeno sobre a referência e diferença praticamente nula entre durações. O checkpoint auxiliar da época 29 também ficou próximo desses resultados.

A diferença de AP50 com confiança HRNet entre época 60 e early stopping foi +0,0039 ponto percentual; IC95% por bootstrap espacial em blocos de 20 km: [−0,0535; +0,0627] pontos percentuais. Com confiança própria, a diferença foi −0,1747 ponto percentual; IC95% espacial [−0,3081; −0,0397]. O bootstrap usa 116 blocos e 5.000 reamostragens e descreve a incerteza espacial deste fold, sem medir variação entre seeds de treinamento.

Os resultados sugerem que, nesta configuração e seed, prolongar o treino não resolve a transferência de erros sintéticos para erros reais nem a qualidade da confiança. Isso é uma interpretação dos resultados, não uma demonstração de que toda estratégia agnóstica falha.

## Proveniência

Métricas extraídas de `summary.json` e `README.md` da campanha; durações de `pipeline_status.json`. Checkpoints, código, dados e banco sintético permanecem na raiz congelada da campanha:

/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_agnostic_es_vs60_20261105
