# SegRefiner — triagem de loss

Candidatos concluídos: 2/2. Cada candidato: 3 épocas, treino completo, validação proxy fixa e confirmação na validação completa.

Resultados de validação, não de teste. Loss: BCE + alpha × textura + lambda × Tanimoto com complemento.

| Candidato | Alpha | Lambda | Época selecionada | IoU (%) | Recall (%) | Precision (%) | AP50 all (%) | AR50 all (%) | GTC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bce | 0 | 0 | 2 | 71.370 | 87.183 | 79.736 | 30.976 | 42.488 | 0.30421 |
| bce_tanimoto | 0 | 1 | 2 | 71.372 | 87.182 | 79.740 | 30.797 | 42.464 | 0.30441 |

Cada variante contém `validation_full/metrics.json`, probabilidades e máscaras nativas, diagnósticos por patch e a matriz máscara × confiança para AP50.

Os candidatos são comparados por métricas de validação; losses totais de pesos diferentes não têm a mesma escala. O resultado serve para selecionar uma investigação posterior e não confirma desempenho de um treinamento longo.
