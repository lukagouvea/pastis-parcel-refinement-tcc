# CascadePSP — GDL e brightness/contrast

Candidatos confirmados: 8/8. Três épocas por candidato; seleção AP/AR em 64 patches, confirmação em 482; sem teste.

| Entrada | Loss | Brilho/contraste | Época | AP50 (%) | AR50 (%) | Média AP/AR (%) | IoU (%) | Boundary IoU (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10bands | bce_edge | False | 2 | 33.072 | 41.862 | 37.467 | 71.156 | 74.071 |
| 10bands | bce_edge | True | 2 | 33.061 | 41.859 | 37.460 | 71.144 | 74.084 |
| 10bands | gdl | False | 3 | 30.209 | 42.482 | 36.345 | 71.138 | 73.953 |
| 10bands | gdl | True | 3 | 30.220 | 41.519 | 35.870 | 71.102 | 73.451 |
| rgb | bce_edge | False | 2 | 33.268 | 42.287 | 37.778 | 71.123 | 74.167 |
| rgb | bce_edge | True | 2 | 33.199 | 42.239 | 37.719 | 71.125 | 74.188 |
| rgb | gdl | False | 3 | 30.464 | 42.366 | 36.415 | 71.154 | 73.782 |
| rgb | gdl | True | 3 | 30.282 | 42.227 | 36.254 | 71.069 | 73.704 |

Vencedores por entrada: rgb_baseline_geometry, 10bands_baseline_geometry.

## Conclusão

Concluído em 02/11/2026 às22h16 BRT: oito candidatos em cerca de35min48s, incluindo resolução e preflight. Auditoria final: 8/8, hashes/checkpoints/históricos/coortes corretos, vencedores conferidos, sem teste.

BCE+Edge com flips/rotações e sem brightness/contrast venceu pelo critério médio AP/AR em ambas as entradas. GDL sem fotometria aumentou AR em relação à BCE+Edge (+0,079 ponto noRGB e +0,621 emdez bandas), mas reduziu AP em cerca de2,8pontos. Não houve ganho consistente com a fotometria adicional neste piloto. Três épocas e uma execução por combinação não estabelecem o efeito em treinamentos longos ou a significância das diferenças pequenas.

HRNet coarse na mesma validação: AP50 34,373%, AR50 42,554%; ambas as métricas gerais continuam acima dos refinadores desta ablação.
