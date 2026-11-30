# Ajuste U-Net2D OOF: 80% reais e 20% sintéticas fortes

Dez bandas; treino1–3/val4/test5. O dataset OOF existente foi reutilizado por instrução explícita do usuário. Seus produtores têm dependência indireta do fold5; estes resultados não representam um teste externo completamente independente.

| Modelo | Melhor época do ajuste | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 próprio (%) | AR50 (%) | AP50 confiança U-Net2D (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net2D original | — | 71.317 | 73.020 | 80.890 | 85.768 | 33.336 | 41.420 | 33.336 |
| cascade | 2 | 71.904 | 72.752 | 82.626 | 84.712 | 35.552 | 43.272 | 34.814 |
| segrefiner | 0 | 71.378 | 72.977 | 80.875 | 85.874 | 31.352 | 42.159 | 33.867 |
