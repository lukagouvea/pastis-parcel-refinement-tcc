# Cascade: 80% reais HRNet/U-Net2D e 20% sintéticas fortes

Melhor época: 2; épocas concluídas: 8. Dez bandas; treino1–3/val4/test5.
OOF existente reutilizado por solicitação do usuário; há dependência indireta do fold5. O teste não é externo completamente independente.

| Produtor | Máscara | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 (%) | AR50 (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| hrnet | coarse | 72.014 | 73.513 | 81.804 | 85.750 | 37.036 | 45.477 |
| hrnet | refined | 72.231 | 72.976 | 83.007 | 84.766 | 36.935 | 44.925 |
| unet2d | coarse | 71.317 | 73.020 | 80.890 | 85.768 | 33.336 | 41.420 |
| unet2d | refined | 71.769 | 72.725 | 82.692 | 84.455 | 35.369 | 43.161 |

AP50 refinado usa confiança própria; comparação auxiliar fixa usa confiança do respectivo produtor.

| Produtor | Pixels alterados | Corrigidos | Erros novos | Saldo | AP50 confiança produtor (%) |
|---|---:|---:|---:|---:|---:|
| hrnet | 284831 | 153142 | 131689 | 21453 | 36.248 |
| unet2d | 305701 | 171401 | 134300 | 37101 | 34.587 |
