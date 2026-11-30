# Cascade: 80% reais HRNet/U-Net2D e 20% sintéticas fortes

Inicialização upstream.
Loss bce_edge; melhor época: 4; épocas concluídas: 10. Dez bandas; treino1–3/val4/test5.
OOF existente reutilizado por solicitação do usuário; há dependência indireta do fold5. O teste não é externo completamente independente.

| Produtor | Máscara | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 (%) | AR50 (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| hrnet | coarse | 72.014 | 73.513 | 81.804 | 85.750 | 37.036 | 45.477 |
| hrnet | refined | 71.601 | 73.531 | 82.577 | 84.343 | 35.186 | 44.702 |
| unet2d | coarse | 71.317 | 73.020 | 80.890 | 85.768 | 33.336 | 41.420 |
| unet2d | refined | 71.187 | 73.232 | 82.125 | 84.239 | 32.594 | 42.109 |

AP50 refinado usa confiança própria; comparação auxiliar fixa usa confiança do respectivo produtor.

| Produtor | Pixels alterados | Corrigidos | Erros novos | Saldo | AP50 confiança produtor (%) |
|---|---:|---:|---:|---:|---:|
| hrnet | 247119 | 121676 | 125443 | -3767 | 35.771 |
| unet2d | 253525 | 132579 | 120946 | 11633 | 33.242 |

| Coarse | Inicialização | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 próprio (%) | AR50 (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| hrnet | Pré-treino sintético | 72.162 | 74.011 | 82.298 | 85.420 | 37.693 | 46.582 |
| hrnet | Original Cascade | 71.601 | 73.531 | 82.577 | 84.343 | 35.186 | 44.702 |
| unet2d | Pré-treino sintético | 71.654 | 73.692 | 82.022 | 85.004 | 35.745 | 44.419 |
| unet2d | Original Cascade | 71.187 | 73.232 | 82.125 | 84.239 | 32.594 | 42.109 |
