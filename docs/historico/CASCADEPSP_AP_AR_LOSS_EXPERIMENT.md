# CascadePSP — triagem de losses por AP/AR

Solicitação de 02/11/2026: descobrir qual loss vence usando AP/AR como critério, em RGB e dez bandas.

## Protocolo em execução

- Nova triagem: 16 candidatos, oito losses × duas entradas, três épocas por candidato. Losses: native, BCE, BCE+Tanimoto, Dice, BCE+Dice, BCE+Boundary, BCE+Boundary Dice e BCE+Edge.
- Mediana temporal, HRNet OOF e divisão geográfica originais: treino folds 1–3 (1.455 patches), validação fold 4. Sem arrays ou métricas do teste.
- Mesmos batch 4, seed 42, augmentation, Adam, learning rate, AMP, milestones e vendor da campanha original.
- Única alteração de objetivo de seleção: `engine.score = 0.5*(AP50 all + AR50 all)`, aplicada antes do baseline e de qualquer retomada. MultiStepLR independe de métricas; o piloto não aplica early stopping.
- Melhor época escolhida nos 64 patches fixos, com min_delta 1e-4. Confirmação do checkpoint exato nos 482 patches; ranking final das losses por média AP/AR nessa confirmação, um vencedor por entrada.
- Background/margem=0, crop=1 e void excluído, conforme protocolo existente. Métricas auxiliares e AP/AR small/medium preservadas nos logs e JSONs.
- Nenhum novo treinamento completo será iniciado automaticamente nesta triagem.

## Por que uma nova triagem

A recuperação de épocas antigas foi testada e rejeitada pela auditoria: baseline idêntico, mas trajetória de treino divergente. Um probe com mesmos pesos/batch/seed obteve loss idêntica e gradiente conv1 diferente em até 0,00015259. O modo determinístico estrito acusa `adaptive_avg_pool2d_backward_cuda` sem implementação determinística. O [diagnóstico](../../reports/cascade_cuda_reproducibility_20261102.json) registra os resultados e fontes primárias PyTorch.

Por isso, todos os 16 candidatos são treinados novamente e selecionados online; nenhuma confirmação antiga é misturada com resultados da nova triagem. As fontes originais e campanhas anteriores permanecem intactas.

## Implementação e verificações

Código do treinador/vendor importado do snapshot original, com o score de seleção substituído explicitamente pelo controlador próprio. Código/configuração/splits/proveniência/filas vinculados por hashes. Históricos devem conter épocas 0–3 e `best_epoch` deve coincidir com a seleção cronológica AP/AR antes da confirmação entrar no ranking.

Resultados, arquivos de métricas, históricos e pesos são auditados por hashes. Retomadas rejeitam resultados alterados depois da publicação. Staging nativo isolado por campanha e candidato, limite de 3 GiB de pico + 2 GiB de reserva, arquivado com fsync/hashes somente após fechar todos os writers; fallback SSD. Passaram 100 testes CPU e revisão independente do modo fresh.

## Acompanhamento

Campanha física: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_losses_ap_ar_fresh_20261102`.

Atalho do workspace: `runs/cascade_losses_ap_ar_20261102`. Logs em `logs/`, estado em `pipeline_status.json`, resultados/auditorias por candidato em `results/` e `cases/`, ranking progressivo em `README.md` e `summary.json`. O vencedor final só é publicado após 16/16 confirmações.

[TensorBoard](http://localhost:6007), grupo `cascade_losses_ap_ar`: losses, métricas, curvas e predições. Campanha iniciada às 17h24 BRT; previsão inicial de 60–75 minutos, sujeita ao tempo real dos treinos e I/O.

A tentativa anterior de recuperação está preservada em `runs/cascade_losses_ap_ar_replay_failed_20261102` e não contribui para o ranking novo.
