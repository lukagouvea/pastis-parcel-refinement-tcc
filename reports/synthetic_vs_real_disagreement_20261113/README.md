# Diferenças das coarses em relação ao ground truth

Comparação pareada nos mesmos2433patches; classe1parcela, classes0/2fundo,19ignorado. Erro=FP+FN, dividido pelos pixels válidos. Não confundir com1-IoU, cujo denominador é a união.

V2 de treino reconstruída exatamente com seed42 nas épocas1e60, quatro réplicas por patch:19464máscaras. Não é auditoria de todas as60épocas. Banco fixo: máscaras primárias salvas dos cinco folds. Forte: corrupções efetivamente consumidas na época1doajuste, deduplicadas porpatch.

| Coarse | Máscaras | Pixels errados por máscara | Errados/validos (%) | FP/validos (%) | FN/validos (%) | IoU agregada (%) |
|---|---:|---:|---:|---:|---:|---:|
| HRNet OOF | 2433 | 2013.1 | 13.597 | 8.360 | 5.237 | 71.499 |
| U-Net2D OOF | 2433 | 2080.3 | 14.050 | 8.562 | 5.488 | 70.673 |
| Sintética v2 · treino | 19464 | 1663.0 | 11.232 | 3.901 | 7.331 | 74.028 |
| Sintética v2 · validação fixa | 2433 | 1596.1 | 10.780 | 3.829 | 6.951 | 75.032 |
| Sintética forte · ajuste80/20 | 2433 | 4046.7 | 27.332 | 6.942 | 20.390 | 40.953 |
