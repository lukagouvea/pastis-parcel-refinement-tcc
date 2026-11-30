# U-Net2D de parcelas — mediana temporal e cinco produtores OOF

Treinamento solicitado em08/11/2026 para gerar coarses compatíveis com o SegRefiner sintético v2 já selecionado. Campanha real: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/unet2d_median_oof_20261108`. Configuração: `configs/unet2d_temporal_median.json`. Início do controlador:08/11 às11h04 BRT. A campanha está em execução; o dataset OOF completo ainda não está concluído.

Arquitetura convencional U-Net2D de quatro reduções,larguras32/64/128/256/512,duas convoluções3×3+BatchNorm+ReLU por bloco,upsampling por convoluções transpostas e skips concatenados. O arquivo de arquitetura foi copiado sem alteração da implementação histórica; a nova fábrica o instancia explicitamente com10 canais e3 classes,sem pesos pré-treinados. A campanha antiga de20 classes/milho e sua normalização permanecem intactas.

## Protocolo correspondente à HRNet mediana

- Mesmas imagens medianas de todas as datas,mesmos2.433 patches e mesmos alvos preparados pela campanha HRNet mediana. `inputs/` é um link ao cache de imagens/alvos existente,com manifest/array hashes verificados. Não lê coarses de qualquer produtor para treinar.
- Fundo0,parcela1,margem artificial2; void19 ignorado. Mesma margem2×2/stride1 e avaliação binária `argmax(logits)==1`.
- Normalização exclusivamente pelos pixels dos três folds de treino de cada produtor,igual à HRNet,aplicada também à validação/teste desse produtor. Não usa a normalização por fold da U-Net histórica.
- Cinco produtores independentes,100 épocas cada,Adam LR0,001 constante,batch4,BF16,seed1,duas workers,quatro threads,sem augmentation,scheduler ou early stopping. Cada produtor reinicia do zero.
- CE principal em três classes,ignorando void. A U-Net não possui a cabeça OCR auxiliar da HRNet; não há loss auxiliar duplicada artificialmente.
- Melhor checkpoint escolhido somente pela IoU binária de validação. Teste/exportação depois das100 épocas do respectivo produtor.

| Produtor | Treino geográfico | Validação | Teste/exportação |
|---|---|---|---|
| 1 | 1,2,3 | 4 | 5 |
| 2 | 2,3,4 | 5 | 1 |
| 3 | 3,4,5 | 1 | 2 |
| 4 | 4,5,1 | 2 | 3 |
| 5 | 5,1,2 | 3 | 4 |

## Logs e retomada

TensorBoard: `http://localhost:6007/#scalars`,agora dedicado à U-Net. Os logs dos treinos anteriores do SegRefiner continuam preservados nos diretórios originais.

Runs `fold_N/train` e `fold_N/val`:um ponto por época1–100,mesmos tags `loss/loss` e `metrics/{iou,precision,recall,gtc,ap,ar}`. Ambos são medidos com o modelo em avaliação,sem augmentation,no conjunto completo da respectiva fase. A avaliação extra do treino não altera pesos nem orienta seleção. Online loss fica separada em `fold_N/optimization`,tag `optimization/online_epoch_loss`. Não há `train_batches`.

`training/fold_N/history.json` registra optimization/train/val; `progress.json` registra a última época e a melhor validação. Um último checkpoint e um melhor checkpoint por produtor,sem snapshots por época. A retomada restaura modelo,Adam,RNG e sampler; uma época não confirmada é refeita e seus eventos são substituídos,inclusive em interrupção antes do primeiro checkpoint. O histórico também é restaurado se a interrupção ocorrer após salvar o checkpoint final mas antes do resumo.

Fila: `queue_status.json`; logs `logs/fold_N.log` e `queue.log`. Um erro interrompe a fila. Para retomar a mesma campanha:

```bash
docker exec -d pastis-median-campaign /bin/bash -lc 'exec env TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 /opt/venv/bin/python -u /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/unet2d_median_oof_20261108/code/scripts/run_unet2d.py run --campaign /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/unet2d_median_oof_20261108 >> /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/unet2d_median_oof_20261108/queue.log 2>&1'
```

Não iniciar uma segunda instância enquanto a fila atual estiver ativa; a trava evita dois controladores na mesma campanha.

## Coarses OOF

Cada patch é exportado uma vez pelo produtor cujo treino e validação excluem seu fold:

```text
coarse/official_out_of_fold/
  masks/<id>.npy          # binária uint8,argmax das3 classes==1
  classes/<id>.npy        # classes0/1/2,uint8
  probabilities/<id>.npy  # softmax FP32,3×128×128
  metadata/<id>.json      # modelo,produtor,split,época,pesos,norma,datas e hashes
```

A auditoria final verifica cobertura exata2.433,ausência de IDs extras/duplicados,exclusão de treino/validação por produtor,época selecionada,SHA dos pesos/arquivos,normalização,modo temporal,dimensão contra GT,conversão binária e probabilidades finitas/normalizadas. A classe original deve corresponder ao máximo de probabilidade,tolerando somente empates/roundoff FP32; não se reescrevem classes por empates na softmax.

O dataset somente estará completo quando a fila e `coarse/provenance_audit.json` indicarem conclusão válida. Resultados parciais por produtor ficam em `test/fold_N`; `results.json` consolida médias/DP entre produtores.

## Verificação e previsão inicial

210 testes CPU passaram,incluindo gradientes nas dez bandas,saída3 classes,retomada exata,histórico final,recuperação de eventos da primeira época,void,normalização/splits e adulteração/ausência/inconsistência de coarses. Revisão independente concluída,com os dois achados de logs/auditoria corrigidos e testados.

Preflight/benchmark GPU real:duas passagens de64 patches de treino e avaliações separadas de treino/validação,perdas e parâmetros finitos,atualização da cabeça confirmada. Seus pesos não entram na produção. Estimativa de benchmark:2h22 para a campanha; primeiras dez épocas reais do produtor1:aproximadamente12,1s por época,projetando1h40–2h se o ritmo continuar. A duração depende de carga/IO e desempenho das fases posteriores; não é prazo garantido.

## Refinamento posterior

O SegRefiner permanece fixo no checkpoint sintético v2 da época18,SHA256 `34850e66a055502525f43ec2956922ad88cd4c3283b0e05752aff36e5af67a60`. A referência está registrada na configuração para a futura avaliação das coarses U-Net. Não foi retreinado nem selecionado com os testes da U-Net; não há refinamento automático nesta fila. A avaliação posterior deve manter o fold5 de teste e usar o produtor1 da U-Net,sem ajustar pesos ou parâmetros pelo teste.
