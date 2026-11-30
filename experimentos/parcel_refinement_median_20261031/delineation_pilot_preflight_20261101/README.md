# SegRefiner — triagem de loss

Candidatos concluídos: 5/5. Cada candidato: 1 épocas, treino completo, validação proxy fixa e confirmação na validação completa.

Resultados de validação, não de teste. Pesos e fórmulas estão congelados na configuração de cada candidato.

| Candidato | Loss | Época selecionada | IoU (%) | Recall (%) | Precision (%) | AP50 all (%) | AR50 all (%) | GTC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dice | 1 × dice | 1 | 1.648 | 1.836 | 13.825 | 0.000 | 0.000 | 0.87438 |
| bce_dice | 1 × bce + 1 × dice | 1 | 2.132 | 2.387 | 16.619 | 0.000 | 0.000 | 0.90523 |
| bce_boundary | 1 × bce + 1 × boundary | 1 | 2.133 | 2.387 | 16.690 | 0.000 | 0.000 | 0.90518 |
| bce_boundary_dice | 1 × bce + 1 × boundary_dice | 1 | 2.131 | 2.387 | 16.572 | 0.000 | 0.000 | 0.90544 |
| bce_edge | 1 × bce + 1 × edge | 1 | 2.132 | 2.387 | 16.619 | 0.000 | 0.000 | 0.90523 |

Cada variante contém `validation_full/metrics.json`, probabilidades e máscaras nativas, diagnósticos por patch e a matriz máscara × confiança para AP50.

Os candidatos são comparados por métricas de validação; losses totais de pesos diferentes não têm a mesma escala. O resultado serve para selecionar uma investigação posterior e não confirma desempenho de um treinamento longo.
