# CascadePSP RGB com quatro coarses: treinamento completo

Configuração selecionada na triagem concluída: `rgb_synthetic_4`, BCE, Adam, LR inicial 0.000225, batch 4. A nova execução reinicia dos pesos pré-treinados originais do CascadePSP, mantendo os parâmetros vencedores.

- Treino: folds 1, 2 e 3, 1.455 patches.
- Validação: fold 4 completo, 482 patches, em todas as épocas.
- Teste final: fold 5, 496 patches, executado automaticamente depois da seleção do checkpoint.
- Quatro variantes sintéticas por patch/época, regeneradas deterministicamente a cada época pelo mesmo gerador do SegRefiner. Mantido o orçamento da triagem: cada variante apresentada quatro vezes, total de 16 apresentações por patch/época, 23.280 amostras e 5.820 batches.
- Até 30 épocas, early stopping com paciência 6 e melhora mínima de AP50 de 0.0001. LR multiplicado por 0.1 nas épocas 15 e 24, caso alcançadas.
- Seleção por AP50 com confiança HRNet; relatório final também inclui AP com confiança própria, IoU, boundary IoU, precisão, recall e AR.

A triagem anterior usou máscaras OOF globais para a validação, produzidas por uma HRNet que incluiu o fold 5 no treino. Nesta execução, as máscaras do fold 4 são regeneradas com o checkpoint HRNet treinado nos folds 1–3 e selecionado no fold 4, época 21. O teste usa esse mesmo checkpoint HRNet. O código de treino sintético lê apenas imagens e alvos dos folds 1–3. A configuração foi escolhida a partir de experimentos anteriores; esta execução não torna retroativamente inéditos os dados já usados no histórico da pesquisa.

Execução iniciada em 05/11/2026 às 10h18 BRT. Raiz: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_synthetic_rgb4_full_20261105`.

Antes do treino: 170 testes CPU passaram, revisão independente concluída, exportação dos 482 patches de validação concluída e preflight GPU aprovado com perda/gradientes finitos e atualização efetiva dos pesos. O teste final permanece na fila até o término do treino.

O código, configuração, divisão, seleção e hashes dos dados são congelados na raiz. A fila executa `validation_coarses → preflight → full → test`. Estado em `pipeline_status.json`; treinamento em `full/rgb_synthetic_4/progress.json` e `history.json`; resultado consolidado em `summary.json` após o teste. Os hashes já existentes do fold 5 são copiados na preparação e seus arrays são verificados somente na etapa final.

Preparação e execução, dentro do container `pastis-median-campaign`:

```bash
/opt/venv/bin/python scripts/run_cascade_synthetic_full.py prepare --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_synthetic_rgb4_full_20261105 --config configs/cascade_synthetic_full.json
/opt/venv/bin/python scripts/run_cascade_synthetic_full.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_synthetic_rgb4_full_20261105
```

Os modos `run` e `verify` reexecutam a cópia congelada do código. Repetir `run` retoma checkpoints e etapas concluídas após verificar sua integridade.
