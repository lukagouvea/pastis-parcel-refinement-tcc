# CascadePSP: reduzir erros novos sem perder correções úteis

Concluído em10/11/2026 às12h15 BRT, em1h10. Quatro casos executaram3épocas cada, todos selecionando a época0. A penalização reduziu erros novos, mas perdeu correções úteis e piorou IoU/AP; o baseline foi mantido e seu teste anterior reutilizado. Consulte os [resultados finais](../../reports/cascade_preservation_results_20261110.md).

Experimento solicitado em10/11/2026, focado somente no CascadePSP. Dez bandas, mesmo OOF U-Net2D existente e mesma mistura80/20: quatro apresentações OOF e uma sintética forte por patch/época. Treino nos1455patches folds1–3, validação nos482patches fold4; um único resultado escolhido por validação seguirá ao teste5 de496patches. O OOF mantém a dependência indireta do fold5 já conhecida e aceita pelo usuário.

Ponto de partida comum: Cascade80/20 selecionado na época2, SHA256 `3de85e125ec346a5c275eff19b5b643958a35c59775357dbac18f97a14110dcf`. Quatro reinícios independentes do mesmo checkpoint/seed42, com otimizadores novos:

| Caso | Peso da penalização |
|---|---:|
| control |0|
| preserve_025 |0,25|
| preserve_05 |0,5|
| preserve_1 |1|

A BCE média dos seis heads permanece. O termo adicional atua somente no head final, nos pixels em que a coarse já coincide com o GT: `mean(relu(0.25 - (2*GT-1)*logit))`, restrita a esses pixels válidos. Penaliza perder a classe correta com uma pequena margem; não penaliza mudanças corretas em pixels originalmente errados. GT não filtra a saída da rede durante inferência.

Adam LR1e-5/WD1e-4, batch4, AMP1024/clip1, scheduler plateau geométrico fator0,5/paciência2/min1e-7. Até10épocas por caso, early stopping após3épocas sem melhoria na seleção de preservação. Sem inferência completa dos patches de treino a cada época.

Na validação, o baseline corrigiu168.798pixels e introduziu121.941erros novos. Um candidato só pode ser escolhido se:

- Manter pelo menos90%da contagem de correções úteis do baseline (não exige corrigir exatamente os mesmos pixels).
- Não reduzir IoU, BoundaryIoU ou AP50 próprio em relação ao baseline.
- Criar menos erros novos; entre elegíveis, essa quantidade é minimizada.

Se ninguém superar o baseline sob essas condições, o resultado anterior é mantido e seu teste é reutilizado, sem declarar ganho nem selecionar uma cópia da coarse. Se houver vencedor, apenas esse checkpoint é avaliado no fold5; a confiança própria é principal e a confiança U-Net2D é alternativa auxiliar fixada antes do teste.

Auditorias por época incluem transições de pixels e métricas completas por patch, além das corrupções realmente usadas. A retomada restaura todo o estado no fim da época; replay exato testado em CPU, sem alegação de bitwiseCUDA. Código/config/dados ficam congelados no SSD, preservando os experimentos anteriores.

Raiz: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_preservation_unet_oof80_20261110`.

Fila: `preflight → baseline → control → preserve_025 → preserve_05 → preserve_1 → select → test → report`.

Dentro de `pastis-median-campaign`, a partir de `/workspace/pastis-parcel-refinement`:

```bash
/opt/venv/bin/python scripts/run_cascade_preservation.py prepare --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_preservation_unet_oof80_20261110 --config configs/cascade_preservation.json
/opt/venv/bin/python scripts/run_cascade_preservation.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_preservation_unet_oof80_20261110
/opt/venv/bin/python scripts/run_cascade_preservation.py verify --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_preservation_unet_oof80_20261110
```

Estado em`pipeline_status.json`; curvas em`trials/{caso}/history.json`; seleção em`selection/result.json`; resultado final em`README.md`/`summary.json`.
