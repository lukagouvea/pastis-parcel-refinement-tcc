# SegRefiner: treinamento completo com quatro máscaras sintéticas

Concluído em 157.6 minutos. Treinou 8 épocas, checkpoint da época 2, com parada após seis épocas sem melhora suficiente de AP50 na validação. Dez bandas, AdamW, LR inicial3e-6, quatro máscaras por patch/época. Treino1455 patches (folds1–3), validação482 (fold4), teste496 (fold5).

## Teste no fold 5 com coarses reais da HRNet

| Métrica (%) | HRNet | SegRefiner | Diferença (p.p.) |
|---|---:|---:|---:|
| IoU | 72.01 | 72.03 | +0.02 |
| Boundary IoU | 73.51 | 73.48 | -0.03 |
| Precisão | 81.80 | 81.86 | +0.06 |
| Recall | 85.75 | 85.71 | -0.04 |
| AP50 com confiança HRNet | 37.04 | 37.46 | +0.42 |
| AR50 | 45.48 | 46.14 | +0.66 |

AP50 com confiança própria do SegRefiner: 34.69%. AP50 com confiança HRNet foi definido no protocolo antes do teste.

Ganho de AP50 com confiança HRNet: +0.423 p.p.; IC95% bootstrap pareado por patch [+0.206, +0.663] p.p. O intervalo fica acima de zero, mas não representa toda a dependência espacial entre patches e não demonstra generalização entre seeds.

A melhora de AP50 e AR50 foi modesta. IoU e precisão aumentaram muito pouco; boundary IoU e recall tiveram pequenas quedas. A máscara mudou em cerca de0.136% dos pixels válidos em relação à HRNet.

Somente o treino usou coarses sintéticas. Validação e teste usaram a mesma HRNet treinada em1–3, selecionada em4 (época21), com normalização calculada no treino. As coarses do teste são predições reais HRNet, sem geração sintética a partir dos alvos do fold5.

Raiz: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_synthetic_4_full_20261105`. Pesos: `full/ten_bands_adamw_3em06/best_model.pth`. SHA256: `14b9b2d3a02dad94bee29b6e9e93b19fb1d74772a09efbdbbb426e735493054c`. Métricas e auditorias no `summary.json` e arquivos `completion.json`.
