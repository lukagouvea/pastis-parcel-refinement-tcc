# SegRefiner — triagem de loss

Candidatos concluídos: 5/5. Cada candidato: 3 épocas, treino completo, validação proxy fixa e confirmação na validação completa.

Resultados de validação, não de teste. Pesos e fórmulas estão congelados na configuração de cada candidato.

| Candidato | Loss | Época selecionada | IoU (%) | Recall (%) | Precision (%) | AP50 all (%) | AR50 all (%) | GTC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dice | 1 × dice | 2 | 71.352 | 86.929 | 79.928 | 28.735 | 42.541 | 0.30113 |
| bce_dice | 1 × bce + 1 × dice | 2 | 71.370 | 87.170 | 79.747 | 30.492 | 42.391 | 0.30419 |
| bce_boundary | 1 × bce + 1 × boundary | 1 | 71.370 | 87.084 | 79.819 | 30.863 | 42.492 | 0.30310 |
| bce_boundary_dice | 1 × bce + 1 × boundary_dice | 2 | 71.362 | 87.155 | 79.750 | 29.869 | 42.432 | 0.30425 |
| bce_edge | 1 × bce + 1 × edge | 2 | 71.337 | 87.167 | 79.708 | 28.930 | 42.134 | 0.30475 |

Cada variante contém `validation_full/metrics.json`, probabilidades e máscaras nativas, diagnósticos por patch e a matriz máscara × confiança para AP50.

Os candidatos são comparados por métricas de validação; losses totais de pesos diferentes não têm a mesma escala. O resultado serve para selecionar uma investigação posterior e não confirma desempenho de um treinamento longo.
