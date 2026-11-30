# SegRefiner v2 — 60 épocas e curvas de treino/validação

Execução solicitada pelo usuário em07/11/2026. Campanha real: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_agnostic_v2_60_20261107`. Configuração: `configs/segrefiner_agnostic_v2_60.json`. O controlador iniciou em07/11 às10h15 BRT; a fila contém somente `preflight` e `long_60`. São60 épocas fixas, sem early stopping, sem um treino adicional de15/30 épocas e sem avaliação automática com produtores no teste.

Protocolo: coarses sintéticas v2, quatro réplicas regeneradas por patch/época, treino nos1.455 patches dos folds1–3 e validação sintética fixa nos482 patches do fold4. Dez bandas, mediana temporal, pesos LR originais, AdamW3e-6, seed42, batch3, decoder e sete conexões espectrais treináveis. Nenhuma previsão de produtor entra no treino, monitoramento ou seleção. O fold5 não é aberto por essa fila.

## Curvas corretas para acompanhar o ajuste

TensorBoard: `http://localhost:6007/#scalars`, dedicado à pasta `tensorboard/long_60/curves` dessa campanha. Os eventos antigos continuam preservados, mas não entram nessa visualização.

- `train` e `validation` usam os mesmos tags e a mesma unidade de passo: **época**, de0(baseline pré-treino) a60.
- `loss/total` e `loss/bce`: curvas comparáveis de perda, medidas com o modelo em modo de avaliação, sem augmentations/dropout, usando bancos de máscaras fixos nos dois splits.
- `metrics/denoising_iou` e `metrics/denoising_dice`: métricas da cabeça de denoising sobre as mesmas entradas fixas. Não são métricas da pipeline completa de refinamento nativo.
- `optimization/loss/online_epoch_mean`: a perda média online durante a otimização, em um run separado. Não é misturada com a perda fixa de validação.

O monitor de treino usa todos os1.455 patches, uma coarse fixa por patch(seed1741); a validação usa o banco principal fixo(seed1729). Ambos usam crop256/padding20, o mesmo `q_sample` com timestep `patch_id%6` e RNG local `seed+patch_id`. BCE é agregada por pixels válidos; textura, pelo suporte válido da textura. A perda total respeita o mesmo peso de textura(configurado0). Os monitores não otimizam pesos nem alteram o RNG do treino.

Os pontos são descarregados para o disco ao terminar cada avaliação por época. A época0 fica disponível após o monitoramento inicial completo. Cada novo par de pontos aparece após uma época de otimização e o monitoramento correspondente; não há116mil pontos por batch nesse painel. Os scalars por batch estão desativados nessa configuração.

A validação nativa de refinamento permanece em `tensorboard/long_60/diagnostics/validation` e orienta scheduler e melhor checkpoint pelo protocolo anterior. O banco de estresse é usado somente após selecionar os melhores pesos, sem realimentar o treino.

## Armazenamento e retomada

Histórico: `trials/long_60/history.json`, incluindo perdas online, monitoramento fixo train/validation e métricas nativas por época. Cópias pequenas dos resultados do monitoramento em `trials/long_60/monitoring/epoch_XX.json`.

Um `last_checkpoint.pt` é sobrescrito a cada época para retomada exata, além dos melhores pesos; os pesos finais são salvos ao concluir. A nova configuração não exporta máscaras/probabilidades nativas em todas as épocas, somente métricas e imagens limitadas no TensorBoard. Confirmação final e estresse conservam suas saídas.

A retomada restaura pesos, otimizador, scheduler, scaler, histórico e RNG. O TensorBoard descarta eventos a partir da primeira época não confirmada no checkpoint para substituir pontos de uma época interrompida. O número de passos de otimização continua registrado no checkpoint, mas não é usado como eixo das curvas de época.

## Evidência e acompanhamento

198 testes CPU passaram, incluindo alinhamento de eventos, hashes de bancos, preservação de RNG e retomada com pesos idênticos. Revisão independente não encontrou problemas importantes/críticos. O preflight GPU real passou: perdas finitas, atualização de todas as sete bandas extras, buffers originais preservados e RNG CPU/CUDA inalterado pelo monitoramento. Pico de memória5,83GiB.

- Estado da fila: `pipeline_status.json`.
- Preflight: `gpu_preflight.json` e `logs/01_preflight.log`.
- Treino: `logs/02_long_60.log`.
- Controlador: `controller.log`.
- Comando e caminhos: `launch.json`.

Os resultados finais ainda dependem da conclusão das60 épocas. Os logs permitem inspecionar divergência de perda e métricas entre treino e validação, mas nenhum diagnóstico de overfitting foi antecipado.
