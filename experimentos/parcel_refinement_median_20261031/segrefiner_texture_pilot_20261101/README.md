# SegRefiner — triagem do peso da textura

Candidatos concluídos: 3/3. Cada candidato: três épocas, treino completo, validação proxy fixa e confirmação na validação completa.

Resultados de validação, não de teste. Alpha é o peso em BCE + alpha × textura.

| Alpha | Época selecionada | IoU (%) | Recall (%) | Precision (%) | AP50 all (%) | AR50 all (%) | GTC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 1 | 71.385 | 87.026 | 79.887 | 30.130 | 42.234 | 0.30229 |
| 1 | 1 | 71.373 | 87.089 | 79.818 | 30.656 | 42.398 | 0.30312 |
| 0 | 2 | 71.370 | 87.183 | 79.736 | 30.976 | 42.488 | 0.30421 |

Cada variante contém `validation_full/metrics.json`, probabilidades e máscaras nativas, diagnósticos por patch e a matriz máscara × confiança para AP50.

Os candidatos são comparados por métricas de validação; losses totais de alphas diferentes não têm a mesma escala. O resultado serve para selecionar uma investigação posterior e não confirma desempenho de um treinamento longo.
