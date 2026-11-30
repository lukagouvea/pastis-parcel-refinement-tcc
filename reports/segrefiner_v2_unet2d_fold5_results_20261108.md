# SegRefiner v2 → U-Net2D real,fold5

496 patches de teste; checkpoint selecionado na época18 por validação sintética. Sem treino ou ajuste no teste.

| Métrica (%) | U-Net2D | U-Net2D + SegRefiner v2 | Diferença (p.p.) |
|---|---:|---:|---:|
| IoU | 71.317 | 71.378 | +0.061 |
| Boundary IoU | 73.020 | 72.977 | -0.044 |
| Precisão | 80.890 | 80.875 | -0.015 |
| Recall | 85.768 | 85.874 | +0.106 |
| AP50 próprio do produtor/refinador | 33.336 | 31.352 | -1.984 |
| AR50 | 41.420 | 42.159 | +0.739 |

AP50 auxiliar com confiança U-Net2D nas máscaras refinadas: 33.867%. Não houve escolha de mistura ou de checkpoint pelo teste.

Mesma mediana temporal de dez bandas, alvo de parcelas com margem como fundo e void19 ignorado, mesmas regras de inferência/métricas da campanha congelada. Coarses originais U-Net2D produtor1: treino1–3,val4,test5.

Checkpoint SHA256: `34850e66a055502525f43ec2956922ad88cd4c3283b0e05752aff36e5af67a60`.

Verificação independente: 13,865 pixels válidos alterados (0.1899%). Contagens TP/FP/FN e cobertura conferidas; 213 testes passaram.

Resultados completos: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_v2_unet2d_fold5_20261108`.

O ganho de IoU é pequeno (+0,061 p.p.) e os contornos pioram ligeiramente (-0,044 p.p.). O AP50 cai 1,984 p.p. usando a confiança própria do refinador; mantendo a confiança original da U-Net2D, o AP50 auxiliar sobe de 33,336% para 33,867% (+0,531 p.p.). Portanto, o resultado não representa uma melhora consistente em todas as métricas.
