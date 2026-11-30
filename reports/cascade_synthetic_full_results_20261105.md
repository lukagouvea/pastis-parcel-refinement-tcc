# CascadePSP RGB4: resultado do treinamento completo

Treino nos folds 1–3 (1.455 patches), validação no fold 4 (482), teste final no fold 5 (496). Quatro variantes sintéticas por patch/época, cada uma apresentada quatro vezes. RGB, BCE, Adam LR 0.000225, batch 4.

Execução concluída em 115.4 minutos. Foram treinadas 8 épocas; checkpoint selecionado na época 2. O limite era 30 épocas, com parada após seis épocas sem melhora suficiente de AP50 na validação.

## Teste no fold 5

| Métrica (%) | HRNet | CascadePSP | Diferença (p.p.) |
|---|---:|---:|---:|
| IoU | 72.01 | 71.92 | -0.10 |
| Boundary IoU | 73.51 | 73.44 | -0.07 |
| Precisão | 81.80 | 82.03 | +0.23 |
| Recall | 85.75 | 85.36 | -0.39 |
| AP50 com confiança HRNet | 37.04 | 37.20 | +0.16 |
| AR50 | 45.48 | 45.95 | +0.47 |

AP50 com confiança própria do CascadePSP: 34.46%. A confiança HRNet foi fixada no protocolo antes do teste.

O ganho de AP50 com confiança HRNet foi +0.160 p.p.; IC95% bootstrap pareado por patch [-0.079, +0.435] p.p. O intervalo inclui zero, portanto o ganho não é conclusivo. O bootstrap não representa toda a dependência espacial entre patches.

O resultado aumentou um pouco AP50, AR50 e precisão, com pequenas quedas de IoU, boundary IoU e recall. Não houve melhora clara e geral sobre a HRNet. A maior parte da adaptação ocorreu nas duas primeiras épocas; prolongar até a oitava não superou o checkpoint selecionado.

A validação desta execução usa HRNet treinada nos folds 1–3 e selecionada no 4, diferentemente da OOF global usada na triagem anterior. Na validação, AP50 com confiança HRNet passou de 35.844% (HRNet) para 36.178% (Cascade). Resultados de validação das duas campanhas não devem ser comparados como se as entradas fossem iguais.

Raiz: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_synthetic_rgb4_full_20261105`. Checkpoint: `full/rgb_synthetic_4/best_model.pth`, SHA256 `a096dc4f1711f39dc6b55047731879ca243385fdf76d70c07af6b72750168a5d`. Métricas finais: `summary.json`.
