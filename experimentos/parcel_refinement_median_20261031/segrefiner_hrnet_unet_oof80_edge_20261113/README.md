# SegRefiner: pré-treino sintético + BCE+Edge80/20

Dez bandas; treino1–3/val4/test5. Pré-treino sintético60épocas, checkpoint18 reutilizado. Ajuste6épocas, melhorépoca0. Coarses reaisHRNet/UNet2D50/50 dentrodos80%;20%sintéticasfortes.

| Segmentador | Métrica (%) | Antes | Depois | Δ (p.p.) |
|---|---|---:|---:|---:|
| hrnet | iou | 72.014 | 72.100 | +0.085 |
| hrnet | boundary_iou | 73.513 | 73.492 | -0.021 |
| hrnet | precision | 81.804 | 81.768 | -0.035 |
| hrnet | recall | 85.750 | 85.910 | +0.160 |
| hrnet | ap | 37.036 | 34.218 | -2.818 |
| hrnet | ar | 45.477 | 45.919 | +0.442 |
| unet2d | iou | 71.317 | 71.378 | +0.061 |
| unet2d | boundary_iou | 73.020 | 72.977 | -0.044 |
| unet2d | precision | 80.890 | 80.875 | -0.015 |
| unet2d | recall | 85.768 | 85.874 | +0.106 |
| unet2d | ap | 33.336 | 31.352 | -1.984 |
| unet2d | ar | 41.420 | 42.159 | +0.739 |

AP50primária comconfiançaprópria; auxiliar comconfiançadosegmentador registradaemsummary.json. OOFexistentereutilizado:permanecemdependênciasindiretasdotesteexterno.
