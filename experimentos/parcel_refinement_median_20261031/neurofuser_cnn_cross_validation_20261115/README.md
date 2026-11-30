# NeuroFuser CNN — validação cruzada

Cinco splits oficiais; split1 reutilizado;100 épocas em cada produtor; melhor IoU de validação.

| Métrica | Antes (%) | Depois (%) | Δ (p.p.) |
|---|---:|---:|---:|
| iou | 71.130 ± 0.262 | 71.136 ± 0.569 | 0.006 ± 0.383 |
| boundary_iou | 73.173 ± 0.508 | 74.028 ± 0.374 | 0.854 ± 0.223 |
| precision | 80.459 ± 1.144 | 82.140 ± 0.993 | 1.681 ± 0.743 |
| recall | 86.006 ± 0.946 | 84.173 ± 1.247 | -1.833 ± 1.303 |
| ap | 30.855 ± 1.081 | 33.875 ± 0.871 | 3.020 ± 0.418 |
| ar | 38.448 ± 1.070 | 42.333 ± 0.920 | 3.884 ± 0.251 |

Média não ponderada e DP amostral entre5folds; diferenças pareadas calculadas antes do arredondamento. AP50 usa a confiança de cada modelo. Cascade correspondente ao split, com dependência indireta OOF previamente aceita.
