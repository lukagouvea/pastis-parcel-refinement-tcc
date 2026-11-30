# Ajuste U-Net2D: 80% OOF e 20% sintéticas fortes

Concluído em10/11/2026 às02h18 BRT, em2h59. Cascade:8épocas, melhor2. SegRefiner:6épocas, melhor0 (pesos sintéticos de entrada preservados pela seleção). Os dois testes de496patches e o relatório terminaram. Consulte os [resultados finais](../../reports/unet_oof80_strong20_results_20261110.md).

Treino solicitado em 09/11/2026 para CascadePSP e SegRefiner, somente no primeiro split: folds1–3 para treino,4 para validação e5 para teste final. Dez bandas de mediana temporal PASTIS.

O usuário explicitamente determinou usar o dataset OOF U-Net2D existente, sem regenerar coarses ou treinar outros produtores. Essa origem é preservada: alguns produtores que criaram o OOF de treino/validação usaram o fold5 no treino ou na seleção. O relatório registra `indirect_test_fold_dependency=true` e `independent_outer_test=false`. Nenhum novo produtor U-Net2D será treinado nesta campanha.

Cada patch tem cinco apresentações por época: quatro com a coarse OOF e uma com uma corrupção forte nova do GT. São exatamente5820amostras OOF e1455sintéticas por época (7275 no total), com augmentations de cada arquitetura. As duas redes usam as mesmas máscaras sintéticas nativas para o mesmo patch/época/seed42.

As corrupções combinam2–3operações, sem identidade, buscando IoU0,20–0,55 com o GT. Para alvos vazios, buscar15–40% de falsos positivos nos pixels válidos. Máximo32tentativas; casos fora da faixa são registrados com sua severidade real. Guardar os detalhes das1455corrupções efetivamente consumidas em `training/{modelo}/synthetic_epochs/epoch_XX.json`.

Pontos de partida: SegRefiner sintético v2 época18; CascadePSP sintético v2 época43. Otimizadores reiniciados. SegRefiner: decoder/bandas extras, AdamW LR1e-6; Cascade: todos os parâmetros, Adam LR2,25e-5. Máximo30épocas, early stopping paciência6, seleção pela média IoU/BoundaryIoU das482coarses OOF reais do fold4. A época0 permanece elegível se o ajuste não melhorar a validação. Nenhuma inferência completa dos patches de treino é adicionada por época.

Os dois treinos devem terminar antes dos testes nos496patches fold5. AP50 próprio é principal; AP50 com confiança original da U-Net2D é auxiliar fixado antecipadamente. Os resultados comparam os refinadores com a coarse original; não se escolhe mistura de confiança pelo teste.

Raiz: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/unet_oof80_strong20_refiners_20261109`.

Fila: `preflight → cascade → segrefiner → test_cascade → test_segrefiner → report`.

Código/config/hashes ficam congelados em uma nova raiz SSD. Retomada restaura pesos, otimizador, scheduler, AMP, RNG e sampler no fim da época; replay exato foi verificado com modelos CPU pequenos, sem alegar equivalência bit a bit do backward CUDA do vendor.

Dentro do container `pastis-median-campaign`, a partir de `/workspace/pastis-parcel-refinement`:

```bash
/opt/venv/bin/python scripts/run_unet_mixed_refiners.py prepare --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/unet_oof80_strong20_refiners_20261109 --config configs/unet_oof_mixed_refiners.json
/opt/venv/bin/python scripts/run_unet_mixed_refiners.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/unet_oof80_strong20_refiners_20261109
/opt/venv/bin/python scripts/run_unet_mixed_refiners.py verify --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/unet_oof80_strong20_refiners_20261109
```

Consultar `pipeline_status.json` para o estado; `training/{cascade,segrefiner}/history.json` para curvas; `test/{cascade,segrefiner}/` para testes selados; `README.md`/`summary.json` para a comparação final.
