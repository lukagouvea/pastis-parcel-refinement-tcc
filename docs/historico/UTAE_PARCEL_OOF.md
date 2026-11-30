# U-TAE de talhões — OOF temporal

Pedido15/11/2026. Usuário escolheu série temporal completa das10bandas e datas; adaptar a tarefa para fundo0/interior1/margem2,void19ignorado. Campanha separada `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/utae_parcel_temporal_oof_20261115`.

Modelo semântico oficial VSainteuf/utae-paps, fontes congeladas por SHA256 em `code/parcel_utae/vendor`. Encoder64/64/64/128;decoder32/32/64/128;out_conv32/3;16heads;d_model256,d_k4. Inicialização oficial do zero,1.082.313parâmetros. Pesos dos classificadores de culturas anteriores não são usados neste novo treino.

Entrada:38–61observações Sentinel2 por patch128×128; todas as aquisições e a ordem original preservadas. Datas em dias desde2018-09-01. Média/DP calculados com pixels temporais exclusivamente dos três folds de treino de cada produtor. Padding zero depois da normalização. Nenhuma mediana ou descarte temporal no segmentador; o cache mediano existente é compartilhado apenas para GT e imagens de exibição/refinadores.

Cinco splits oficiais:123/4/5,234/5/1,345/1/2,451/2/3,512/3/4.100épocas cada,AdamLR0.001,BF16,seed1,sem augmentation/scheduler/early stopping. Microbatch2,acumulação2,batch efetivo4; grupo final ponderado pela quantidade real de pixels válidos. BatchNorm do decoder usa microbatch2, não batch4 simultâneo. Validação completa a cada época seleciona maior IoU binária do interior; teste só após terminar100épocas. Métricas de treino são online; não existe inferência completa extra do treino por época.

Armazenamento: não duplica séries. `temporal_inputs` guarda apenas índices,hashes,dimensões,contagens,estatísticas e datas; `inputs` referencia GT/imagens medianas existentes. Exporta1máscara binária,3classes e3probabilidadesFP32 por patch,somente pelo produtor que excluiu seu fold em treino/validação. Cada metadata aponta SHA dos pesos,fontes,série bruta e alvo,normalização e datas. Checkpoints restauram pesos,Adam,RNG,sampler,histórico e melhor estado. Entradas brutas são verificadas antes de treino/retomada,antes do teste e na auditoria final.

Saídas: `coarse/official_out_of_fold/{masks,classes,probabilities,metadata}`, `coarse/provenance_audit.json`, `training/fold_N`, `test/fold_N`, `tensorboard/fold_N`, `results.json`, `metrics.csv`, `README.md`. Resultados incluem IoU,boundaryIoU,precision,recall,AP50,AR50,por fold e média±DP amostral entre os5folds. Não foi solicitado refinar estas coarses com Cascade nesta campanha. Comparações com modelos medianos também diferem pela entrada temporal, não só pela arquitetura.

Execução/retomada:

```bash
docker exec -d -e TF_CPP_MIN_LOG_LEVEL=3 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 pastis-median-campaign /bin/bash -lc 'exec /opt/venv/bin/python -u /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/utae_parcel_temporal_oof_20261115/code/scripts/run_utae_parcel.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/utae_parcel_temporal_oof_20261115 >> /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/utae_parcel_temporal_oof_20261115/controller.log 2>&1'
```

Status real exige processo vivo e logs recentes, não somente JSON. Controlador sequencial espera os filhos sem uso de tokens; não iniciar monitoramento ativo do agente. Conclusão requer auditoria e `completion.json`. Os novos dados do experimento ficam no SSD; não criar cache de cópias das séries ou guardar logits por aquisição.
