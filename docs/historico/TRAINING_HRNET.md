# HRNet — campanha PASTIS com primeiro timestamp

Campanha: `runs/hrnet_first_timestamp_oof_20261029/`.

## Protocolo executado

- HRNet com OCR e largura base 48, usando o código recebido em `../HRNet/hrnet.py`, sem alteração da arquitetura.
- Dez bandas Sentinel-2 da primeira aquisição disponível de cada patch (`timestamp_index=0`). Não é uma mediana temporal; datas e índices são registrados.
- 2.433 patches anotados, com máscara semântica e IDs de instância correspondentes.
- Background `0`, crop `1`, margem `2`; void `19` ignorado na loss e nas métricas.
- Janelas 2 × 2 com passo 1 na máscara original de instâncias. Mais de um ID válido marca os pixels válidos da janela como margem. Background participa da comparação; IDs em void não participam; sobreposições são combinadas por união.
- Cinco experimentos geográficos oficiais, cada um com três folds para treino, um para validação e um para teste. Cada patch é exportado uma vez, pelo produtor que não o usou no treino nem na seleção de checkpoint.
- Normalização por banda estimada exclusivamente nas primeiras aquisições dos patches de treino de cada produtor. Estatísticas e IDs ficam no `split_manifest.json` de cada fold.
- 100 épocas por produtor, Adam, learning rate 0,001, seed 1, batch 4, bf16, duas workers e quatro threads de CPU.
- Loss: entropia cruzada principal + 0,4 × entropia cruzada auxiliar, ambas ignorando void. Batches inteiramente void não atualizam os pesos.
- Checkpoint escolhido pela maior IoU binária de validação. Teste somente após o treinamento; sem seleção de modelo pelo teste.

A configuração exata está em [configs/hrnet_first_timestamp.json](../../configs/hrnet_first_timestamp.json) e foi copiada para a campanha. Fontes e testes foram congelados em `code/`, com hashes em `source_provenance.json`. Os arquivos preparados têm hashes conferidos antes de cada fold.

## Métricas

A saída principal gera três logits por pixel. A coarse binária é `argmax(logits) == 1`; margem e background resultam em `0`. O alvo de três classes recebe a mesma conversão binária. A validade é preservada pelo alvo original: void continua ignorado.

Todas as métricas usam essa avaliação binária:

| Métrica | Definição e agregação |
| --- | --- |
| IoU | TP / (TP + FP + FN), acumulando pixels válidos da fase |
| Recall | TP / (TP + FN), acumulando pixels válidos da fase |
| Precision | TP / (TP + FP), acumulando pixels válidos da fase |
| GTC | Definição histórica de GTC, componentes com conectividade 4, ponderação pela área predita; menor é melhor |
| AP / AP50 | Área sob a curva precision-recall de objetos, componentes com conectividade 8, correspondência IoU estritamente > 0,5, confiança média de P(crop) por componente |
| AR / AR50 | Recall final dos objetos com o mesmo critério IoU > 0,5 |

AP e AR são médias por patch, seguindo a campanha anterior. Não são AP/AR COCO em múltiplos limiares. Void é removido das duas máscaras antes da extração dos componentes e não participa das áreas ou dos escores.

### Avaliação complementar por tamanho

Foi acrescentado o cálculo de AP50/AR50 para objetos pequenos (1–1.024 pixels) e médios (1.025–9.216 pixels), usando as máscaras OOF e probabilidades salvas. O filtro de área é aplicado independentemente nos componentes preditos e de referência, após excluir void.

O [relatório por tamanho](../../runs/hrnet_first_timestamp_oof_20261029/reports/ap_ar_by_size/README.md) contém tabelas por fold, médias, contagens de objetos e CSVs por patch. As médias incluem zero nos patches sem objetos da faixa; patches totalmente void são excluídos. A faixa `all` reproduz os valores originais como controle.

A avaliação roda em CPU e acompanha a conclusão dos folds restantes. Seu estado fica em `reports/ap_ar_by_size/monitor.json` dentro da campanha, com fontes próprias congeladas em `reports/ap_ar_by_size/code/`. Os valores também estão no TensorBoard em `fold_<n>/test_by_size`, tags `objects/{all,small,medium}/{ap50,ar50}`. O código congelado do treinamento permanece inalterado.

Casos vazios mantêm a convenção histórica: AP/AR zero quando não há predições ou alvos; denominadores de métricas de pixels protegidos com mínimo 1. Patches totalmente void não participam da agregação. GTC sem área predita é 1 se houver objetos de referência, e 0 se não houver.

As funções de GTC e AP50/AR50 foram comparadas com as funções históricas em 100 pares sintéticos, com concordância numérica. As definições de conectividade distintas entre GTC e AP/AR são preservadas e explicitadas.

## TensorBoard e acompanhamento

TensorBoard: **http://localhost:6006** enquanto o container `pastis-hrnet-campaign` estiver ativo.

Diretório: `runs/hrnet_first_timestamp_oof_20261029/tensorboard/`.

Cada fold tem as fases `train`, `val`, `test` e o stream `train_batches`. São registrados:

- IoU, GTC, Recall, Precision, AP e AR por época; aliases AP50 e AR50.
- Loss total, principal e auxiliar; loss por batch no stream separado.
- IoU por classe de treinamento, learning rate, duração da época e pico de memória da GPU.
- Painéis com RGB do primeiro timestamp, alvo e predição de três classes, alvo e coarse binários, P(crop), P(margem) e erros FP/FN. Void aparece em cinza; as mesmas amostras são acompanhadas ao longo das épocas.

Arquivos úteis dentro da campanha:

- `queue_status.json`: fold ativo, jobs pendentes, finalizados ou falhos.
- `logs/queue.log` e `logs/fold_<n>.log`: saída da fila e dos produtores.
- `training/fold_<n>/progress.json`: última época concluída e melhor época.
- `training/fold_<n>/history.json`: métricas de treino e validação por época.
- `training/fold_<n>/{last_checkpoint,best_checkpoint}.pt`: retomada e checkpoint selecionado.
- `test/fold_<n>/metrics.json` e `per_patch.csv`: avaliação dos patches held-out.
- `results.json`: resultados dos folds concluídos, média e desvio padrão amostral por métrica.
- `benchmark.json`: medições na GPU e estimativa de duração.
- `eta_from_first_epoch.json`: estimativa atualizada após a primeira época completa de produção.
- `environment.json`: versões do ambiente e GPU.

## Máscaras coarse OOF

Após concluir cada produtor, seus patches de teste serão exportados para:

```text
runs/hrnet_first_timestamp_oof_20261029/coarse/official_out_of_fold/
├── masks/<patch_id>.npy           # Coarse binária uint8
├── classes/<patch_id>.npy         # Predição das três classes
├── probabilities/<patch_id>.npy   # P(background), P(crop), P(margem)
└── metadata/<patch_id>.json       # Fold, checkpoint, data, regra e hashes
```

Ao final, a fila verificará a cobertura exata e os hashes dos artefatos. A auditoria ficará em `coarse/provenance_audit.json`. As máscaras não estão completas enquanto essa auditoria final não tiver passado.

## Fila e retomada

Os cinco produtores executam sequencialmente na única GPU, cada um seguido por avaliação e exportação OOF. A fila para em caso de erro. Travas impedem dois escritores na mesma campanha ou no mesmo fold.

Para retomar a campanha no container existente:

```bash
docker exec -d pastis-hrnet-campaign /opt/venv/bin/python -u \
  /workspace/pastis-parcel-refinement/runs/hrnet_first_timestamp_oof_20261029/code/scripts/run_hrnet.py \
  run --campaign /workspace/pastis-parcel-refinement/runs/hrnet_first_timestamp_oof_20261029
```

A retomada usa o último checkpoint completo, incluindo otimizador, RNG e ordem de embaralhamento. Uma época interrompida será refeita. Configuração, fontes e cache são conferidos. Os treinos curtos de verificação estão em campanhas separadas com `smoke` no nome e não entram nos resultados de produção.

O benchmark com batch 4 projetou aproximadamente **18,4 horas** para cinco folds de 100 épocas, incluindo uma estimativa para checkpoints e exportação. A primeira época completa de produção confirmou a ordem de grandeza: 117,7 segundos de treino e 11,7 segundos de validação no fold 1, com projeção total de **18,3 horas**. A faixa de planejamento é **16 a 24 horas**, sujeita a carga da máquina, escrita de checkpoints e variação entre épocas.

A fila iniciou em 29/10/2026 às 23:51, no horário de São Paulo. A projeção central de conclusão é **30/10/2026 por volta de 18:10**, mantendo a máquina e o container ativos. Os horários medidos e a projeção detalhada estão em `eta_from_first_epoch.json`.

O fine-tuning dos refinadores não está nesta fila. Sua futura divisão em treino, validação e teste permanece uma etapa separada, sem validação cruzada dos refinadores.
