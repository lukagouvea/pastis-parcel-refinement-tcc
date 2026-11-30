# SAMRefiner: HRNet e U-Net2D

RGB da mediana temporal; busca em24patches de validação por split;36configurações nos dois backbones. Configuração comum aos dois produtores escolhida por IoU/BoundaryIoU. Teste em todos2433patches, uma vez por produtor.

| Produtor | Métrica (%) | Antes, média ± DP | Depois, média ± DP | Δ pareado (p.p.) |
|---|---|---:|---:|---:|
| hrnet | iou | 71.499 ± 0.315 | 68.131 ± 0.689 | -3.368 ± 0.545 |
| hrnet | boundary_iou | 73.525 ± 0.461 | 70.518 ± 0.713 | -3.007 ± 0.464 |
| hrnet | precision | 80.374 ± 1.827 | 73.206 ± 1.610 | -7.168 ± 0.263 |
| hrnet | recall | 86.692 ± 1.895 | 90.813 ± 1.313 | 4.121 ± 0.604 |
| hrnet | ap | 34.740 ± 1.678 | 14.512 ± 2.771 | -20.228 ± 1.254 |
| hrnet | ar | 43.310 ± 1.728 | 22.158 ± 3.230 | -21.152 ± 1.700 |
| unet2d | iou | 70.665 ± 0.483 | 67.666 ± 0.537 | -2.999 ± 0.310 |
| unet2d | boundary_iou | 73.174 ± 0.237 | 70.251 ± 0.388 | -2.922 ± 0.305 |
| unet2d | precision | 79.842 ± 1.232 | 72.849 ± 1.127 | -6.993 ± 0.276 |
| unet2d | recall | 86.049 ± 1.654 | 90.518 ± 1.336 | 4.469 ± 0.386 |
| unet2d | ap | 31.314 ± 1.321 | 13.931 ± 1.853 | -17.382 ± 1.126 |
| unet2d | ar | 39.288 ± 1.389 | 21.149 ± 2.067 | -18.139 ± 1.469 |

AP50 própria usa sigmoid dos logits SAM da máscara escolhida. AP50 auxiliar usa confiança do segmentador. Candidatos SAM escolhidos pela IoU prevista pelo próprio SAM; nenhum GT participa da inferência.

OOF existente reutilizado; permanecem dependências indiretas dos folds de teste. Avaliação não é externamente independente.

[Painéis e tabelas](visuals/paineis_e_metricas.pdf) · [Melhor/pior/aleatório](visuals/extremos/melhor_pior_aleatorio.pdf)
