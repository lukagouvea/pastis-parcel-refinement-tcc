# Segundo experimento — mediana temporal

Solicitado em 31/10/2026. A única mudança experimental em relação à campanha do primeiro timestamp é a representação temporal da imagem: mediana por banda e pixel de todas as observações Sentinel-2 disponíveis no patch, calculada nos valores originais antes da normalização. Não há seleção de datas, remoção de nuvens adicional nem média temporal.

## Protocolo preservado

- HRNet com OCR, largura base 48, dez bandas, inicialização do zero, cinco produtores geográficos OOF, 100 épocas por produtor, Adam LR 0,001 constante, batch 4, BF16, seed 1, sem augmentation. CE principal + 0,4 × CE auxiliar; seleção por IoU binária de validação.
- Alvos: crop 1, background 0, margem artificial 2 por janelas de instâncias 2×2, passo 1, união dos pixels válidos. Void 19 ignorado. Avaliação binária com margem como background.
- SegRefiner-LR reinicializado dos mesmos pesos pré-treinados, usando RGB extraído da mesma imagem mediana de dez bandas preparada para a HRNet.
- Refinador com uma divisão fixa: folds 1–3 treino, 4 validação, 5 teste. Mesmos AdamW, losses, augmentation, descongelamento, scheduler, early stopping, batch 3 e máximo de 30 épocas da primeira campanha.
- Sem bypass de 512 pixels; coarses completamente vazias mantidas vazias e incluídas nas métricas.
- Métricas e TensorBoard preservados, incluindo AP50/AR50 all/small/medium. Não reutilizar coarses do primeiro timestamp na nova campanha.

O resultado anterior permanece preservado. Os novos artefatos ficam no SSD em `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/`, com links na pasta `runs/` do projeto.

## Etapas

- [x] Testar a mediana para séries com número par/ímpar de datas, validação das entradas e metadados temporais.
- [x] Adaptar leitores, exportação e auditorias para identificar explicitamente a mediana e compartilhar seu cache entre os modelos.
- [x] Criar configurações iguais às anteriores nos hiperparâmetros, alterando somente modo temporal e caminhos da nova campanha.
- [x] Validar um ciclo curto real e revisar as mudanças.
- [x] Congelar a fila e iniciar preparo → HRNet OOF → AP/AR por tamanho → preparo SegRefiner → treino/teste SegRefiner.

As duas redes continuam recebendo imagens 2D; `timestamps=1` na arquitetura HRNet representa uma imagem composta, não uma data única. Os metadados da mediana terão `timestamp_index=null`, modo `median`, número de observações e datas de origem, evitando atribuí-la incorretamente à primeira aquisição.

## Configurações e execução

- [HRNet com mediana](../../configs/hrnet_temporal_median.json): preserva os hiperparâmetros da HRNet com primeiro timestamp.
- [SegRefiner com mediana](../../configs/segrefiner_hrnet_temporal_median.json): preserva os hiperparâmetros do refinador anterior.
- [Fila e status](../../runs/temporal_median_pipeline_20261031/pipeline_status.json).
- [Log da fila](../../runs/temporal_median_pipeline_20261031/pipeline.log).
- HRNet: `runs/hrnet_median_oof_20261031/`.
- SegRefiner: `runs/segrefiner_median_split123_4_5_20261031/`, criado somente após a conclusão da HRNet.
- TensorBoard: **http://localhost:6007**, com streams `hrnet` e `segrefiner`.

O runner `scripts/run_temporal_median_experiment.py` congela as fontes, configurações e comandos das cinco etapas. A execução usa essas cópias congeladas. Falhas interrompem a sequência; não há início do refinador enquanto a HRNet não produzir e auditar as novas coarses OOF. A retomada ignora as etapas já concluídas e usa os checkpoints das etapas incompletas.

Para acompanhar a HRNet, consulte `queue_status.json`, `logs/fold_<n>.log`, `training/fold_<n>/progress.json` e `tensorboard/` na sua pasta. A preparação inicial das medianas usa CPU e disco antes do treinamento GPU. As máscaras e probabilidades ficam em `coarse/official_out_of_fold/` e a auditoria final em `coarse/provenance_audit.json`.

O SegRefiner usa os mesmos arquivos medianos de `HRNet/inputs/images/`, extraindo RGB pelos índices `[2,1,0]`; não recalcula outra composição temporal. A auditoria rejeita a mistura de coarse/entrada do primeiro timestamp com uma configuração mediana. O refinador exporta seus resultados em `test/`, junto às métricas antes/depois e AP50/AR50 por tamanho.

## Validação e previsão inicial

Passaram **38 testes em CPU**, incluindo casos de mediana fracionária, metadados, cache compartilhado e falha/retomada da fila. Uma revisão independente confirmou os modos temporais e a preservação dos hiperparâmetros.

O ciclo GPU de validação usou cinco patches reais (um por fold), preservando todas as suas datas: executou cinco produtores HRNet de uma época, exportou e auditou as cinco coarses, calculou AP/AR por tamanho e treinou/avaliou o SegRefiner em uma divisão 3/1/1. Os cinco caches coincidiram exatamente com `np.median(series.astype(np.float32), axis=0)` calculado de forma independente. Esses resultados ficam em `preflight/` e não entram nas métricas da produção.

A estimativa inicial da fila completa é **27–35 horas**, baseada nos tempos do primeiro experimento na mesma GPU e sujeita ao early stopping do SegRefiner. A configuração é 100 épocas × 5 produtores HRNet e até 30 épocas do SegRefiner. A previsão poderá ser refinada após as primeiras épocas completas. A conclusão do preparo da fila não significa que os treinamentos terminaram; o status real permanece em `pipeline_status.json`.

Para retomar a fila no container novo:

```bash
docker exec -d pastis-median-campaign /bin/bash -lc 'exec env TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=4 /opt/venv/bin/python -u /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/code/scripts/run_temporal_median_experiment.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031 >> /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/pipeline.log 2>&1'
```
