# Seleção por AP/AR — comparação de checkpoints

Resultados em 482 patches de validação por variante; nenhum teste usado. Seleção por média AP50/AR50, min_delta 1e-4 e desempate cronológico. CascadePSP: treino completo BCE+Edge; SegRefiner: piloto BCE de três épocas. Nenhuma mudança de loss, arquitetura ou trajetória de otimização.

| Variante | Época anterior → AP/AR | AP50 anterior → novo (%) | AR50 anterior → novo (%) | IoU anterior → novo (%) | Boundary IoU anterior → novo (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| cascade_rgb | 9 → 9 | 33.520 → 33.520 | 42.861 → 42.861 | 71.130 → 71.130 | 74.598 → 74.598 |
| cascade_10bands | 17 → 9 | 33.055 → 33.937 | 41.383 → 42.749 | 71.038 → 71.092 | 74.860 → 74.590 |
| segrefiner_rgb | 2 → 1 | 30.976 → 30.879 | 42.488 → 42.491 | 71.370 → 71.370 | 74.032 → 74.020 |
| segrefiner_10bands | 1 → 1 | 30.945 → 30.945 | 42.497 → 42.497 | 71.369 → 71.369 | 74.016 → 74.016 |

HRNet coarse: AP50 34.373% e AR50 42.554% na mesma validação.

CascadePSP seleciona na validação completa já registrada em cada época. SegRefiner seleciona nos mesmos 64 patches do piloto e confirma em 482. RGB época 1 foi recuperado com replay do código congelado original, verificado contra loss/métricas das épocas 0–1 com tolerância absoluta 1e-6.

Os modelos CascadePSP RGB e SegRefiner dez bandas já selecionavam as mesmas épocas; suas métricas permanecem idênticas. Checkpoint CascadePSP dez bandas época 9 não foi recuperado para inferência: a comparação usa suas métricas completas preservadas no histórico. Nenhum teste foi executado nesta comparação.

## Resultado

CascadePSP dez bandas ganhou 0,882 ponto percentual em AP50 e 1,367 em AR50 com a seleção por AP/AR. O AR50 ultrapassou a coarse em 0,196 ponto na validação, mas AP50 permanece 0,435 ponto abaixo. Boundary IoU caiu 0,270 ponto, enquanto IoU subiu 0,055 ponto.

SegRefiner RGB perdeu 0,097 ponto em AP50 e ganhou apenas 0,003 ponto em AR50 na confirmação completa. A vantagem na seleção de 64 patches não se confirmou em 482. As demais duas variantes mantiveram o mesmo checkpoint e as mesmas métricas.

O replay teve suas losses e métricas das épocas 0 e 1 conferidas contra a trajetória original; os hashes de checkpoint, histórico, summary e métricas completas passaram na auditoria final. Foram exportadas 482 máscaras e probabilidades. Não houve nova avaliação do teste.
