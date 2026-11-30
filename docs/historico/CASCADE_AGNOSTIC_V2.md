# CascadePSP: coarses sintéticas v2 e transferência para HRNet/U-Net2D

Concluído em 09/11/2026 às 19h12 BRT, em 4h54. As 60 épocas e os dois testes reais terminaram; o melhor checkpoint sintético foi o da época 43. A IoU subiu pouco (+0,129 p.p. HRNet; +0,123 p.p. U-Net2D), com pequena perda de Boundary IoU e queda de AP50 próprio. A verificação final dos artefatos passou. Consulte o [relatório final](../../reports/cascade_agnostic_v2_results_20261109.md).

Solicitado em 09/11/2026. Protocolo: dez bandas de mediana temporal PASTIS, 60 épocas sem early stopping e quatro máscaras sintéticas regeneradas por patch/época. Treino em 1455 patches dos folds 1–3: 5820 amostras/época, batch 4, 1455 batches.

Validação em 482 patches do fold 4, usando exatamente o banco primário sintético congelado do SegRefiner v2 (seed 1729). Seleção pela média de IoU e Boundary IoU; stress sintético independente (seed 1733) é apenas diagnóstico do checkpoint selecionado. Nenhuma coarse real participa de treino, preflight ou seleção. As imagens e os alvos continuam reais; apenas as coarses são sintéticas.

CascadePSP mantém arquitetura, normalização e BCE médio dos seis heads existentes. Todos os parâmetros treinam. Adam LR 0,000225, weight decay 0,0001, AMP escala 1024, clipping 1; ReduceLROnPlateau fator 0,5/paciência 2/min_lr 1e-7. Inferência direta nativa, limiar 0,5, void19 ignorado e margem2 como fundo.

Depois do treino selado, o mesmo melhor checkpoint sintético é testado nos 496 patches do fold 5, primeiro HRNet e depois U-Net2D, ambos produtor1 (treino1–3/val4/test5). Usar os exports originais já auditados das duas campanhas. Os manifestos de entrada dos testes SegRefiner anteriores são referências fixadas; os resultados desses testes não selecionam pesos nem parâmetros Cascade. AP50 próprio é principal; AP50 mantendo confiança do produtor é auxiliar fixado antecipadamente. Não há busca de misturas no teste.

Raiz congelada: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_agnostic_v2_60_20261109`.

Sequência automática: `preflight → train → hrnet → unet2d → summary`. Código/config/bancos e hashes de imagens/alvos ficam congelados na nova raiz SSD. O treino retoma do último fim de época com pesos, otimizador, scheduler, AMP e RNG preservados.

TensorBoard registra a loss online de otimização e as métricas da validação por época. Não se repete inferência de todos os patches de treino nem se guardam predições de cada época. Loss online e loss de validação têm nomes distintos.

Dentro de `pastis-median-campaign`, a partir de `/workspace/pastis-parcel-refinement`:

```bash
/opt/venv/bin/python scripts/run_cascade_agnostic.py prepare --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_agnostic_v2_60_20261109 --config configs/cascade_agnostic_v2_60.json
/opt/venv/bin/python scripts/run_cascade_agnostic.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_agnostic_v2_60_20261109
/opt/venv/bin/python scripts/run_cascade_agnostic.py verify --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_agnostic_v2_60_20261109
```

Estado em `pipeline_status.json`; curva e métricas em `training/history.json`; checkpoint selecionado em `training/best_model.pth`; testes em `test/{hrnet,unet2d}/`; comparação final em `README.md` e `summary.json`. A existência do diretório não significa que o treino terminou: consultar o estado e os selos de conclusão.
