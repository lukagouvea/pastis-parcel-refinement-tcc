# SegRefiner sintético completo: quatro máscaras por patch

**Concluído em05/11/2026 às19h20 BRT**, incluindo o teste final. Duração total2h38, oito épocas treinadas, melhor checkpoint na época2. No fold5: IoU72.031%, boundary IoU73.484%, precisão81.860%, recall85.712%, AP50 com confiança HRNet37.459%, AR50 46.135%. HRNet: AP50 37.036%; ganho+0.423p.p., IC95% bootstrap por patch[+0.206,+0.663]p.p. AP50 próprio do SegRefiner34.686%. [Relatório final](../../reports/segrefiner_synthetic_full_results_20261105.md).

Treino exclusivo com máscaras sintéticas, sem ajuste OOF posterior. A configuração de imagem/otimizador/LR vem do vencedor auditado da triagem: dez bandas Sentinel-2, AdamW, LR3e-6. O número de variantes agora é quatro; essa mudança ainda não foi comparada experimentalmente com oito no SegRefiner.

- Treino: folds1–3, 1.455 patches. Quatro variantes determinísticas regeneradas por patch/época, uma apresentação por variante: 5.820 amostras/época, batch3, 1.940 batches. Não usamos repetições adicionais das mesmas máscaras.
- Corrupções: mesmo gerador anterior do SegRefiner, com erosão, dilatação, deslocamento, buracos, regiões extras, reamostragem e deformação elástica; probabilidade de identidade10%. Void ignorado; margem tratada como fundo.
- Reinício dos pesos LR pré-treinados originais. Encoder congelado conforme a configuração vencedora; decoder e conexões das sete bandas adicionais treináveis. BCE, sem textura, crop256, padding20, seed42, AMP com escala inicial1024, igual no preflight e no treino.
- Máximo30 épocas; parada após seis épocas sem melhora suficiente de AP50 com confiança HRNet. ReduceLROnPlateau reduz LR pela metade após dois platôs. Melhora mínima0.0001.
- Validação: todos os482 patches do fold4 em cada época. As coarses reais são geradas pelo checkpoint HRNet treinado nos folds1–3, selecionado no4 (época21), com normalização calculada somente no treino. Não usamos a OOF global do fold4 produzida por uma HRNet treinada com o fold5.
- Teste final automático:496 patches do fold5 somente após seleção e auditoria do checkpoint completo. Reportar IoU, boundary IoU, precisão, recall, AP50 próprio/HRNet e AR50. Máscaras vazias seguem o comportamento original do SegRefiner: permanecem vazias e são avaliadas.

Raiz: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_synthetic_4_full_20261105`.

Fila iniciada em05/11/2026 às16h42 BRT. Antes do lançamento,174 testes CPU passaram e a revisão independente terminou sem pendências importantes. Alguns nomes históricos dos campos de resumo/log (`best_proxy_ap50_hrnet`, `proxy_AP50`) foram preservados; nesta execução eles se referem à avaliação de todos os482 patches de validação.

Preflight GPU aprovado com atualização efetiva do decoder e de todas as sete bandas adicionais, preservando os buffers RGB/máscara originais. Pico de alocação5.15GiB. Os482 patches de validação foram exportados com a HRNet correta. A fila executou a avaliação inicial, oito épocas, a confirmação do checkpoint da época2 e o teste final dos496 patches do fold5.

Fila: `validation_coarses → preflight → full → test`. Código, configuração, splits, seleção, hashes dos dados e fila congelados na raiz. Os hashes já existentes do fold5 são apenas copiados na preparação; arrays desse fold são abertos somente no teste final. O loader sintético lê somente imagens/alvos dos folds1–3.

Estado: `pipeline_status.json`. Treino: `full/ten_bands_adamw_3em06/{history,progress,summary}.json`. Resultado após o teste: `summary.json`, protegido por `completion.json`. Checkpoint selecionado: `full/ten_bands_adamw_3em06/best_model.pth`. A retomada preserva pesos, otimizador, scheduler, AMP, aleatoriedade, época e contador de paciência.

Dentro do container `pastis-median-campaign`, a partir do projeto:

```bash
/opt/venv/bin/python scripts/run_segrefiner_synthetic_full.py prepare --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_synthetic_4_full_20261105 --config configs/segrefiner_synthetic_full.json
/opt/venv/bin/python scripts/run_segrefiner_synthetic_full.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_synthetic_4_full_20261105
```

Repetir `run` retoma as etapas e checkpoints após verificar sua integridade. `verify` audita a configuração e os resultados existentes. Os dois modos usam a cópia congelada do código.
