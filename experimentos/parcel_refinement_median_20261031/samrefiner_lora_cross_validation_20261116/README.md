# SAMRefiner++ LoRA — validação cruzada

Cinco splits completos; split1 reutilizado sem alterações, splits2–5 novos. HRNet/U-Net2D50/50 para treino e seleção, CNN somente transferência após pesos escolhidos em cada validação. Rank4/alpha1,1040parâmetros, SGD,LR grid0.001/0.01/0.1,até20épocas/paciência5. Coarse_rank utiliza ranking pela coarse;gt_rank utiliza GT. Não há pré-treino sintético nem coarses sintéticas nesse piloto.

2433patches únicos de teste por produtor e por variante. Média não ponderada de5folds e DP amostral(ddof1). Os dados por fold e ganhos pareados estão emmetrics_per_fold.csv; consolidação emmetrics_mean_std.csv. AP50/AR50 usam tamanhoall. Confiança nativa da máscara selecionada no AP principal; AP auxiliar com confiança do produtor nos JSONs/Excel.

| Variante | Coarse | IoU antes (%) | SAM original (%) | LoRA (%) |
|---|---|---:|---:|---:|
| coarse_rank | hrnet | 71.499 ± 0.315 | 68.131 ± 0.689 | 70.413 ± 0.282 |
| coarse_rank | unet2d | 70.665 ± 0.483 | 67.666 ± 0.537 | 69.767 ± 0.461 |
| coarse_rank | neurofuser_cnn | 71.130 ± 0.262 | 67.943 ± 0.644 | 70.116 ± 0.363 |
| gt_rank | hrnet | 71.499 ± 0.315 | 68.131 ± 0.689 | 70.436 ± 0.365 |
| gt_rank | unet2d | 70.665 ± 0.483 | 67.666 ± 0.537 | 69.718 ± 0.541 |
| gt_rank | neurofuser_cnn | 71.130 ± 0.262 | 67.943 ± 0.644 | 70.072 ± 0.415 |

LoRA melhora SAMRefiner original, mas as médias de IoU continuam inferiores às coarses originais. Duas variantes têm desempenho próximo. A CNN não participa do treino nem da escolha de checkpoints. Permanecem as dependências indiretas das coarses OOF existentes, previamente aceitas; não é teste externo independente da pipeline inteira.

Somente vetores de treino box-only do mesmo SAM/patch são reutilizados entre splits, com igualdade bit a bit verificada naGPU. Adaptadores, seleção e validação são independentes por split. Não foram copiados checkpoints completos do SAM nem embeddings das imagens.

Excel atualizado: aba Resumo CV,linhas43–60(coarse_rank) e61–78(gt_rank). Dados por fold:30observações LoRA,6já existentes mais24novas.
