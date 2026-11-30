# SegRefiner: seleção sintética e comparação de duração

## Resultado final

Concluído em 06/11/2026 às 20h52 BRT. Early stopping: 15 épocas executadas, melhor na 9, 4h24. Prolongado: 60 épocas, melhor validação na 29, 16h42. A execução completa levou 21h28. O treino prolongado não trouxe ganho prático no teste com HRNet; a IoU permaneceu próxima de 72,017% e o AP50 próprio caiu. Consulte a [comparação final](../../reports/segrefiner_agnostic_results_20261106.md).

## Protocolo e registro inicial

Experimento solicitado para comparar early stopping com60 épocas fixas, sem usar produtores de coarse no treino ou na validação. Imagens e alvos continuam sendo dados reais PASTIS; são sintéticas as máscaras coarse. Os hiperparâmetros são escolhas históricas fixadas para manter comparabilidade, não uma alegação de independência de todo o histórico da pesquisa.

| Caso | Limite | Parada | Pesos principais no teste |
|---|---:|---|---|
| early_stop |30épocas|Paciência6|Melhor checkpoint na validação sintética|
| long_60 |60épocas|Sem early stopping|Pesos da época60|

O usuário escolheu explicitamente60 épocas para o segundo caso. Ele também terá o melhor checkpoint sintético avaliado como resultado auxiliar. Nenhum desses checkpoints será escolhido pelo teste.

Os dois casos reiniciam independentemente dos mesmos pesos LR originais, seed42, dez bandas, AdamW3e-6, BCE, batch3, crop256/padding20, AMP1024 e clipping1. O encoder fica congelado nos dois; decoder e conexões das sete bandas adicionais treinam. ReduceLROnPlateau fator0.5/paciência2/mínimo1e-7 é idêntico nos dois. A única diferença planejada é a regra de parada/limite de épocas.

- Treino:1455 patches, folds1–3. Quatro variantes regeneradas por patch a cada época, uma apresentação por variante:5820amostras/1940batches. Mesmo gerador de erosão, dilatação, deslocamento, buracos, blobs, reamostragem e deformação elástica; identidade10%.
- Validação:482 patches, fold4. Uma coarse sintética fixa por patch, seed1729, epoch0. Banco congelado idêntico em todas as épocas e nos dois casos. Distribuição:51dilatações,55identidades,51blobs,82elásticas,67deslocamentos,56reamostragens,67buracos e53erosões.
- Seleção e scheduler: média de IoU e boundary IoU refinados no banco sintético. Não usam confiança de HRNet ou de qualquer produtor.
- Alvo: parcelas agrícolas, margem codificada2 como fundo, void19 ignorado, mesma mediana temporal de dez bandas dos experimentos anteriores.
- Somente após ambos os treinos terminarem: teste comum nos496 patches do fold5 com coarses reais HRNet produtor1 (treino1–3, validação4, teste5). AP com confiança própria é primário; AP com confiança HRNet é auxiliar e foi fixado antes do teste.

O nome da pasta compartilhada de imagens contém`hrnet`, mas o loader de treino/validação usa`load_coarse=False`. A proveniência de treino/validação aceita somente`inputs/images/` e`inputs/targets/`; os testes removem toda a pasta de coarses para verificar essa separação. O código bloqueia acesso aos inputs de teste até que existam os dois resultados de treino auditados.

Raiz: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_agnostic_es_vs60_20261105`.

Fila iniciada em05/11/2026 às23h23 BRT. Suíte CPU182/182 aprovada, teste adicional de retomada exata aprovado e revisão independente sem bloqueios. Preflight real GPU passou com perda finita, atualização do decoder e de todas as novas bandas, buffers RGB/máscara preservados e pico5.15GiB. Primeiro caso iniciado pela avaliação sintética inicial; o segundo e o teste final estão programados na sequência.

Fila: `preflight → early_stop → long_60 → final_comparison`. Estado em`pipeline_status.json`; históricos e checkpoints em`trials/{early_stop,long_60}/`; banco fixo em`validation_bank/`; comparação final em`summary.json` e`README.md`.

Estimativa inicial do caso60:16–18horas, além do tempo do early stopping e dos testes finais. A duração total depende da parada do primeiro. Código, configuração, divisão, imagens/alvos e banco estão congelados; todos os snapshots anteriores permanecem preservados.

Dentro do container`pastis-median-campaign`, a partir do projeto:

```bash
/opt/venv/bin/python scripts/run_segrefiner_agnostic.py prepare --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_agnostic_es_vs60_20261105 --config configs/segrefiner_agnostic.json
/opt/venv/bin/python scripts/run_segrefiner_agnostic.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_agnostic_es_vs60_20261105
```

Os modos`run` e`verify` usam a cópia congelada. Repetir`run` retoma as etapas/checkpoints, preservando otimizador, scheduler, AMP, aleatoriedade, histórico e contador de paciência.
