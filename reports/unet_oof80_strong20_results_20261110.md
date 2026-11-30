# Ajuste U-Net2D OOF: 80% reais e 20% sintéticas fortes

Dez bandas; treino1–3/val4/test5. O dataset OOF existente foi reutilizado por instrução explícita do usuário. Seus produtores têm dependência indireta do fold5; estes resultados não representam um teste externo completamente independente.

| Modelo | Melhor época do ajuste | IoU (%) | Boundary IoU (%) | Precisão (%) | Recall (%) | AP50 próprio (%) | AR50 (%) | AP50 confiança U-Net2D (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net2D original | — | 71.317 | 73.020 | 80.890 | 85.768 | 33.336 | 41.420 | 33.336 |
| cascade | 2 | 71.904 | 72.752 | 82.626 | 84.712 | 35.552 | 43.272 | 34.814 |
| segrefiner | 0 | 71.378 | 72.977 | 80.875 | 85.874 | 31.352 | 42.159 | 33.867 |

## Encerramento

Concluído em 10/11/2026 às 02h18 BRT; duração total2h59, incluindo os dois testes de496patches e o relatório. A proporção foi80%OOF existente e20%sintéticas fortes, somente no split externo solicitado1–3/4/5.

- CascadePSP executou8épocas e selecionou a2; treino durou41min. No teste, IoU aumentou0,587p.p., AP50 próprio2,216p.p. e AR501,852p.p. sobre U-Net2D. Boundary IoU caiu0,269p.p. e recall1,056p.p.; portanto os ganhos não foram uniformes.
- SegRefiner executou6épocas e selecionou a0. Isso significa que treinou, mas nenhuma época de ajuste superou os pesos de entrada na validação. Os pesos selecionados têm exatamente o mesmo SHA256 do checkpoint sintético v2 época18; os resultados finais repetem esse modelo. Treino/validação/confirmação levaram2h06.

A política de seleção foi fixada antes do teste e não houve substituição de checkpoint com base no fold5. A dependência indireta dos produtores OOF em relação ao fold5 permanece explicitamente registrada, conforme a escolha do usuário de reutilizar esse dataset.

Verificação completa dos arquivos congelados, checkpoints, históricos, auditorias sintéticas e selos de testes aprovada após a conclusão (`verify`, exit0).
