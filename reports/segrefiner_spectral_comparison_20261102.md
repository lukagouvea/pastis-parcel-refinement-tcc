# SegRefiner RGB versus dez bandas — resultado do piloto

Fila concluída em 39 min 11 s, em 02/11/2026 às 11h51 BRT. Duas entradas, três épocas cada. Resultados na validação completa de 482 patches; teste não avaliado.

Medianas temporais; mesmos HRNet OOF, split, seed, BCE, batch e orçamento. Melhor checkpoint selecionado no subconjunto fixo de 64 patches por média de IoU/Boundary IoU, com min_delta=1e-4. RGB: época 2; dez bandas: época 1. Margem como background e void excluído.

| Métrica | HRNet coarse | SegRefiner RGB | SegRefiner dez bandas |
| --- | ---: | ---: | ---: |
| IoU (%) | 71.393 | 71.370 | 71.369 |
| Boundary IoU (%) | 74.179 | 74.032 | 74.016 |
| Recall (%) | 87.151 | 87.183 | 87.084 |
| Precision (%) | 79.792 | 79.736 | 79.819 |
| AP50 geral (%) | 34.373 | 30.976 | 30.945 |
| AR50 geral (%) | 42.554 | 42.488 | 42.497 |
| AP50 small (%) | 33.820 | 30.529 | 30.435 |
| AR50 small (%) | 41.688 | 41.639 | 41.623 |
| AP50 medium (%) | 16.585 | 16.193 | 16.328 |
| AR50 medium (%) | 18.219 | 18.095 | 18.095 |
| GTC | 0.30423 | 0.30421 | 0.30318 |

## Interpretação

Neste piloto, dez bandas não trouxeram ganho consistente em relação a RGB. A diferença de IoU foi -0,00084 ponto percentual e a de Boundary IoU foi -0,01591 ponto percentual; Precision e AP medium aumentaram ligeiramente, mas Recall e AP geral caíram. Ambos os refinadores ficaram abaixo da HRNet coarse em IoU, Boundary IoU e AP.

Os pesos das sete bandas adicionais receberam updates positivos em cada uma das três épocas e estavam não nulos no checkpoint selecionado. Portanto, a falta de ganho não se explica por essas conexões terem permanecido congeladas.

O diagnóstico cruzando máscara e score mostra que boa parte da queda de AP vem dos scores: com a máscara refinada e confiança coarse, AP50 é 34,347% (RGB) e 34,331% (dez bandas), contra 30,976% e 30,945% com confiança refinada. O AP coarse é 34,373%. Isso não altera os resultados oficiais, calculados com o score próprio de cada modelo.

As máscaras refinadas mudaram 0,1013% dos pixels válidos em RGB e 0,1507% em dez bandas. Este é um piloto de três épocas com uma seed, sem teste ou múltiplas repetições; não permite concluir que informação espectral nunca ajude.

Fontes: `runs/segrefiner_spectral_pilot_20261102/{rgb,ten_bands}/summary.json`, `history.json`, `validation_full/metrics.json` e `pipeline_status.json`.
