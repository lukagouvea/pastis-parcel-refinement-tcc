# SegRefiner — comparação RGB versus dez bandas

Candidatos concluídos: 2/2. Cada candidato: 3 épocas, treino completo, validação proxy fixa e confirmação na validação completa.

Resultados de validação, não de teste. Pesos e fórmulas estão congelados na configuração de cada candidato.

| Candidato | Loss | Época selecionada | IoU (%) | Recall (%) | Precision (%) | AP50 all (%) | AR50 all (%) | GTC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rgb | 1 × bce | 2 | 71.370 | 87.183 | 79.736 | 30.976 | 42.488 | 0.30421 |
| ten_bands | 1 × bce | 1 | 71.369 | 87.084 | 79.819 | 30.945 | 42.497 | 0.30318 |

Cada variante contém `validation_full/metrics.json`, probabilidades e máscaras nativas, diagnósticos por patch e a matriz máscara × confiança para AP50.

Os candidatos são comparados por métricas de validação; losses totais de pesos diferentes não têm a mesma escala. O resultado serve para selecionar uma investigação posterior e não confirma desempenho de um treinamento longo.
