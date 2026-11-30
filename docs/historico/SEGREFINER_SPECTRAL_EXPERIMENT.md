# SegRefiner — RGB versus dez bandas

Comparação curta autorizada em 02/11/2026 para verificar o efeito da informação espectral. Usa as medianas temporais e as mesmas coarses HRNet OOF já produzidas.

## Protocolo congelado

- Duas entradas: RGB nas bandas `[2,1,0]` e dez bandas na ordem natural do cache PASTIS.
- Mesmo checkpoint inicial; três épocas por entrada; folds 1–3 no treino (1.455 patches), fold 4 na validação (64 patches fixos por época, 482 na confirmação do melhor checkpoint). Fold 5 reservado e não avaliado.
- BCE nas duas entradas, para isolar canais; seed 42; batch 3; AdamW com LR decoder 1e-5, encoder 1e-6 e weight decay zero; AMP e clipping 1.0; mesmos crops 256, padding 20 e augmentations rot90/flip horizontal.
- Seleção por média de IoU e Boundary IoU na validação fixa; inclui checkpoint pré-treinado da época zero. Scheduler ReduceLROnPlateau como no piloto anterior. Nenhuma mudança de estágio neste orçamento de três épocas.
- Primeira convolução expandida para dez bandas + máscara; 8.064 pesos novos, inicializados em zero, em grupo espectral próprio com LR 1e-5. Filtros RGB/máscara e bias da entrada preservados como buffers. Sete bandas adicionais treináveis desde o início, inclusive após retomada ou mudanças de estágio.
- P2/P98 por banda/patch; RGB conserva quantização em 8 bits e normalização ImageNet; demais bandas permanecem float32 e são normalizadas com média/desvio 0.5. Mesma normalização no treino e na inferência.
- Saída binária crop/background; margem colapsada para background; void excluído da loss e das métricas. Sem bypass de 512 pixels. Coarses vazias preservadas e incluídas.

## Evidências antes da fila

86 testes CPU passaram; revisão independente sem findings críticos/importantes. Preflight GPU com pesos reais: logits nos seis timesteps e predição nativa comparados em um patch de validação; três batches reais treinados por entrada. Diferença máxima inicial de logits: 3,1471e-5; máscara nativa idêntica nesse patch. As sete bandas receberam updates positivos; buffers originais permaneceram idênticos; atualização também verificada após restauração e mudança de estágio. Pico alocado da variante dez bandas: 5,825 GiB, batch 3. Essa verificação não constitui evidência de melhora das métricas.

Certificado: `reports/segrefiner_spectral_gpu_preflight_20261102.json`. Código e configuração do preflight vinculados por hashes à campanha; mudanças exigem novo preflight.

## Artefatos e acompanhamento

Campanha: `runs/segrefiner_spectral_pilot_20261102` (SSD). Código, configuração, splits, hashes das entradas e fila congelados dentro da campanha. Logs em `logs/`; estado em `pipeline_status.json`; checkpoints e histórico em `rgb/` e `ten_bands/`; confirmação em `validation_full/` de cada entrada.

TensorBoard: http://localhost:6007, grupo `spectral_pilot`. Logs de loss, métricas, predições, LR, memória GPU e updates por banda espectral. Métricas: IoU, Boundary IoU, GTC, Recall, Precision, AP50/AR50 geral e small/medium, mantendo as definições anteriores.

Estimativa inicial: 40–50 minutos para os dois pilotos sequenciais, baseada no BCE anterior (~18 minutos) e no preflight atual. Treino de três épocas serve para triagem; não é treinamento completo e não usa teste.
