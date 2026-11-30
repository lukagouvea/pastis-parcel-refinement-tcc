# CascadePSP sintético v2: HRNet e U-Net2D

60 épocas; checkpoint selecionado na época 43 somente por validação sintética.

| Produtor | Métrica (%) | Coarse original | + CascadePSP | Diferença (p.p.) |
|---|---|---:|---:|---:|
| HRNet | IoU | 72.014 | 72.143 | +0.129 |
| HRNet | Boundary IoU | 73.513 | 73.453 | -0.060 |
| HRNet | Precisão | 81.804 | 81.618 | -0.186 |
| HRNet | Recall | 85.750 | 86.139 | +0.389 |
| HRNet | AP50 próprio | 37.036 | 34.585 | -2.450 |
| HRNet | AR50 | 45.477 | 45.513 | +0.036 |
| HRNet | AP50 confiança original (auxiliar) | 37.036 | 37.148 | +0.112 |
| U-Net2D | IoU | 71.317 | 71.440 | +0.123 |
| U-Net2D | Boundary IoU | 73.020 | 72.917 | -0.103 |
| U-Net2D | Precisão | 80.890 | 80.751 | -0.139 |
| U-Net2D | Recall | 85.768 | 86.103 | +0.336 |
| U-Net2D | AP50 próprio | 33.336 | 31.869 | -1.466 |
| U-Net2D | AR50 | 41.420 | 41.993 | +0.573 |
| U-Net2D | AP50 confiança original (auxiliar) | 33.336 | 33.785 | +0.450 |

Os dois testes usam exatamente os mesmos pesos; não houve ajuste ou seleção pelo fold5.
Checkpoint SHA256: `084175768af19192dbdfd41154577b1aeee1ddc61d06231c22454536264f2218`.

## Protocolo e duração

Dez bandas; quatro coarses sintéticas por patch de treino, regeneradas a cada época. Treino: folds 1–3 (1455 patches); validação e seleção: banco sintético fixo no fold 4 (482 patches). Teste real: mesmos 496 patches do fold 5 nos dois produtores. Treinaram todos os parâmetros Cascade, com BCE nos seis heads. O mesmo checkpoint selecionado na época 43 foi aplicado aos dois produtores.

Execução concluída em 09/11/2026 às 19h11min55s BRT, em aproximadamente 4h54 (treino: 4h51). As 60 épocas foram completadas. Foram 87.300 batches tentados, 87.272 atualizações e 28 passos descartados pelo controle AMP. Verificação final de hashes, pesos e selos aprovada pelo modo `verify`, exit0.

## Interpretação

A melhoria não foi consistente entre métricas. A IoU subiu 0,129 p.p. na HRNet e 0,123 p.p. na U-Net2D, enquanto Boundary IoU caiu 0,060 e 0,103 p.p. O aumento de recall veio acompanhado de pequena perda de precisão. Somente 0,450% e 0,545% dos pixels válidos foram alterados, respectivamente.

Com confiança própria, o AP50 caiu 2,450 p.p. na HRNet e 1,466 p.p. na U-Net2D. Mantendo a confiança original, houve ganhos auxiliares de 0,112 e 0,450 p.p. Na HRNet o IC95% exploratório de bootstrap pareado por patch inclui zero (−0,131 a +0,354 p.p.); na U-Net2D foi +0,167 a +0,759 p.p. Esses intervalos não corrigem toda a dependência espacial e não medem variação entre seeds de treinamento.

Na validação sintética primária, IoU passou de 74,437% para 86,578%, e Boundary IoU de 80,844% para 89,487%. O banco stress independente também melhorou: IoU de 72,484% para 84,137%. Portanto, o modelo aprendeu a corrigir as corrupções sintéticas, mas esse ganho se transferiu apenas modestamente para erros dos produtores reais. Essa é uma interpretação limitada a esta configuração e seed.

## Comparação com SegRefiner v2

Ambos usaram treino e seleção sintéticos e os mesmos patches/coarses reais no teste. Não houve seleção entre modelos com esses resultados.

| Produtor | Métrica (%) | SegRefiner v2 | CascadePSP v2 |
|---|---|---:|---:|
| HRNet | IoU | 72.100 | 72.143 |
| HRNet | Boundary IoU | 73.492 | 73.453 |
| HRNet | AP50 próprio | 34.218 | 34.585 |
| HRNet | AR50 | 45.919 | 45.513 |
| HRNet | AP50 confiança original | 37.369 | 37.148 |
| U-Net2D | IoU | 71.378 | 71.440 |
| U-Net2D | Boundary IoU | 72.977 | 72.917 |
| U-Net2D | AP50 próprio | 31.352 | 31.869 |
| U-Net2D | AR50 | 42.159 | 41.993 |
| U-Net2D | AP50 confiança original | 33.867 | 33.785 |

Cascade apresentou IoU e AP próprio um pouco maiores que SegRefiner v2, mas Boundary IoU, AR50 e AP com confiança original ficaram menores nos dois produtores. Não há superioridade consistente.

Raiz original congelada: /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_agnostic_v2_60_20261109
