# SegRefiner sintético → coarses U-TAE, fold5

496 patches; checkpoint de dez bandas já treinado, sem novo ajuste. Todas as classes agrícolas1–18 positivas; margem GT→fundo e void19 ignorado.

| Métrica (%) | U-TAE | U-TAE + SegRefiner | Diferença (p.p.) |
|---|---:|---:|---:|
| IoU | 63.320 | 66.902 | +3.582 |
| Boundary IoU | 56.565 | 64.064 | +7.499 |
| Precisão | 67.023 | 72.700 | +5.678 |
| Recall | 91.975 | 89.349 | -2.626 |
| AP50 com confiança U-TAE | 4.769 | 15.466 | +10.697 |
| AR50 | 7.593 | 21.713 | +14.120 |

AP50 com confiança própria do refinador: 12.976%. Diferença AP50 com confiança U-TAE: +10.697p.p., IC95% bootstrap por patch[+9.788, +11.630]p.p.

Coarses reais U-TAE OOF existentes, produtor checkpoint1; normalização histórica registrada como normalization_folds[5], preservada. União das classes agrícolas pode unir parcelas vizinhas; não foram criadas bordas usando GT. As margens artificiais do alvo são as mesmas do treino do refinador. Esta é transferência de produtor, sem escolha de pesos ou mistura de confiança no fold5.

Checkpoint SHA256: `14b9b2d3a02dad94bee29b6e9e93b19fb1d74772a09efbdbbb426e735493054c`. Imagens: mesmas medianas temporais de dez bandas do teste HRNet anterior.

## Interpretação

O modelo melhorou a segmentação em relação às coarses U-TAE, sem novo treinamento. IoU ganhou3.582p.p., boundary IoU7.499p.p., precisão5.678p.p., AP50 com confiança U-TAE10.697p.p. e AR50 14.120p.p.; recall caiu2.626p.p. Com confiança própria do SegRefiner, AP50 foi12.976%, também acima dos4.769% da coarse. Portanto, a melhora envolve a geometria das máscaras, além da pontuação das instâncias.

A máscara mudou em5.872% dos pixels válidos. O número de componentes previstos passou de10704 para16101, ante19056 componentes no alvo. Isso é consistente com maior separação de regiões, embora várias parcelas ainda permaneçam unidas.

Os valores absolutos não são comparáveis ao benchmark histórico de milho: aqui todas as classes agrícolas1–18 foram unidas e avaliadas contra o alvo de parcelas com margens artificiais. O exemplo visual usa o primeiro patch do fold5, definido sem seleção por resultado. A mesma entrada mediana de dez bandas e os mesmos alvos do teste anterior foram mantidos; somente a coarse e sua confiança foram substituídas por U-TAE.

Duração total da avaliação: 7.60minutos. Inferência/avaliação: 436.8s. Referência U-TAE calculada também em CPU, com todas as oito verificações de métricas/contagens coincidindo até1e-12.

Raiz com dados, resultados e auditoria: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_synthetic4_utae_fold5_20261105`. Fontes congeladas em`code/`; dados originais e checkpoint de treinamento preservados.

[Comparação visual do patch10003](/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_synthetic4_utae_fold5_20261105/evaluation/qualitative_patch_10003.png)
