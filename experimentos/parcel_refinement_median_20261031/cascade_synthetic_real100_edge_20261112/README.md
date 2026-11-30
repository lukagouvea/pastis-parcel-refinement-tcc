# Cascade: 100% reais HRNet/U-Net2D, sorteio 50/50

Inicialização synthetic.
Loss bce_edge; melhor época: 1; épocas concluídas: 7. Dez bandas; treino1–3/val4/test5.
OOF existente reutilizado por solicitação do usuário; há dependência indireta do fold5. O teste não é externo completamente independente.

| Produtor | Máscara | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 (%) | AR50 (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| hrnet | coarse | 72.014 | 73.513 | 81.804 | 85.750 | 37.036 | 45.477 |
| hrnet | refined | 72.156 | 74.054 | 83.461 | 84.194 | 37.389 | 46.359 |
| unet2d | coarse | 71.317 | 73.020 | 80.890 | 85.768 | 33.336 | 41.420 |
| unet2d | refined | 71.494 | 73.787 | 83.192 | 83.565 | 35.165 | 43.871 |

AP50 refinado usa confiança própria; comparação auxiliar fixa usa confiança do respectivo produtor.

| Produtor | Pixels alterados | Corrigidos | Erros novos | Saldo | AP50 confiança produtor (%) |
|---|---:|---:|---:|---:|---:|
| hrnet | 223559 | 123925 | 99634 | 24291 | 37.125 |
| unet2d | 255104 | 144692 | 110412 | 34280 | 34.833 |

| Coarse | Experimento | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 próprio (%) | AR50 (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| hrnet | Pré-treino sintético + ajuste 80/20 | 72.162 | 74.011 | 82.298 | 85.420 | 37.693 | 46.582 |
| hrnet | Pré-treino sintético + ajuste 100% real | 72.156 | 74.054 | 83.461 | 84.194 | 37.389 | 46.359 |
| unet2d | Pré-treino sintético + ajuste 80/20 | 71.654 | 73.692 | 82.022 | 85.004 | 35.745 | 44.419 |
| unet2d | Pré-treino sintético + ajuste 100% real | 71.494 | 73.787 | 83.192 | 83.565 | 35.165 | 43.871 |
