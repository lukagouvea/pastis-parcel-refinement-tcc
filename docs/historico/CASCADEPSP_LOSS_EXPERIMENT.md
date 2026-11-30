# CascadePSP — RGB e dez bandas, triagem de losses e treinamento completo

Solicitado em 01/11/2026 após os experimentos SegRefiner. O usuário confirmou **dois treinamentos completos: a melhor loss RGB e a melhor loss de dez bandas**, escolhidas somente pela validação. Esta é uma campanha nova; não altera o CascadePSP upstream nem experimentos antigos.

## Dados e protocolo

- Mesmo cache de mediana temporal por banda/pixel e HRNet OOF mediana do experimento atual. RGB usa índices `[2,1,0]`; dez bandas mantêm a ordem do PASTIS. Sem nova escolha de datas ou filtros de nuvens.
- Divisão geográfica única: folds 1–3 para treino (1.455 patches), fold 4 para validação (482), fold 5 para teste (496). Sem validação cruzada dos refinadores.
- Crop = 1; margem artificial e background = 0. Void 19 excluído de loss e métricas, preservado nos metadados/figuras. Incluir todos os patches, inclusive coarse vazia; sem bypass de área de 512 pixels.
- Treino e inferência direta na resolução nativa 128×128, como no adaptador CascadePSP mediano anterior. Usar somente a coarse HRNet OOF real como entrada. Não misturar máscaras sintéticas derivadas do GT.
- Normalização por banda P2/P98 por patch. RGB recebe média/desvio ImageNet. Na entrada de dez bandas, os três canais RGB recebem a mesma normalização; os demais usam média/desvio 0,5.

## Modelo e inicialização

As fontes em `parcel_cascade/vendor/models/` e a licença são cópias exatas das fontes locais de `CascadePSP/`; o manifesto registra hashes. O modelo ResNet-50/PSP usa o checkpoint RGB pré-treinado original, carregado estritamente e sem download.

A versão de dez bandas expande a primeira convolução de 6 para 13 entradas (dez bandas e três máscaras), as conexões da imagem no último upsampling e na camada final. Os filtros RGB e de máscara são copiados para as posições correspondentes; as sete conexões espectrais novas começam em zero. BN adicional tem estado neutro. A função inicial deve coincidir com a RGB, verificada no preflight.

**Todos os parâmetros são treináveis nas duas versões**, inclusive os filtros espectrais novos. Isso mantém a estratégia de ajuste comparável entre entradas. É diferente da campanha antiga de dez bandas com backbone congelado e apenas suas conexões extras liberadas. Também não se herdam a tarefa milho/resto, as coarses U-Net antigas, a mistura de coarses sintéticas ou os cinco folds de refinamento daquela campanha.

## Matriz de losses: 8 × 2 = 16 candidatos

| Nome | Loss |
| --- | --- |
| `native` | Original CascadePSP multiescala: BCE + L1 + L2 + 5 × Sobel |
| `bce` | BCE |
| `bce_tanimoto` | BCE + Tanimoto com complemento |
| `dice` | Dice macro de crop/background |
| `bce_dice` | BCE + Dice macro |
| `bce_boundary` | BCE + distância assinada de Boundary Loss |
| `bce_boundary_dice` | BCE + Dice de contornos internos |
| `bce_edge` | BCE + L1 balanceada dos pixels de contorno |

As definições de Tanimoto, Dice e contornos são as mesmas das triagens SegRefiner, documentadas em [Tanimoto](SEGREFINER_TANIMOTO_PILOT.md) e [Dice/contornos](SEGREFINER_DELINEATION_LOSSES.md). Cada termo novo tem coeficiente inicial 1; textura Sobel está desativada nas variantes novas. Boundary não é testada isoladamente.

Todas as seis saídas são supervisionadas. Nas variantes novas, calcular a loss de cada head já reamostrado a128×128 e tirar a média dos seis. Na loss nativa, preservar os pesos históricos na ordem `out_224,out_28,out_56,out_28_2,out_28_3,out_56_2`: BCE `(0,1,0.5,1,1,0.5)`, L1/L2 `(1,0,0.25,0,0,0.25)`. Sobel aplica-se à saída final, excluindo toda a vizinhança5×5 do void. As reduções das losses são float32. Não comparar diretamente a escala da loss total entre famílias.

## Triagem curta

Cada candidato inicia no mesmo checkpoint original e usa três épocas, todos os patches de treino e os mesmos 64 patches de validação do SegRefiner. Seed42, Adam2,25e-4, weight decay1e-4, batch4, FP16/GradScaler inicial1024 e clipping de gradiente1. Augmentation sincronizada: rot90 e flips horizontal/vertical. A seed de augmentation é redefinida depois da construção do modelo para que a expansão espectral não mude a sequência de amostras/transformações.

Validar no subconjunto fixo por época, incluindo o modelo inicial na época0. Selecionar checkpoint pela média de IoU e Boundary IoU. Confirmar uma vez na validação completa. Escolher a melhor loss por entrada pela mesma média na validação completa; desempatar por IoU, AP50 e nome estável. Registrar quando a época0 permanecer como melhor checkpoint. Nenhum array do teste é aberto nesta fase.

## Dois treinamentos completos

Reiniciar RGB e dez bandas nos pesos pré-treinados originais, com as losses selecionadas; não continuar os pesos da triagem. Treinar por até30 épocas, validação completa a cada época, early stopping após6 épocas sem ganho de pelo menos1e-4 no critério composto. O encoder permanece treinável. LR decai por0,1 nas épocas15 e24. Demais hiperparâmetros são os mesmos da triagem.

Depois de concluir cada treinamento, avaliar somente o seu melhor checkpoint nos496 patches de teste. Métricas: IoU, GTC, Recall, Precision, Boundary IoU, AP50/AR50 all/small/medium. AP/AR seguem o protocolo histórico já adotado, não COCO AP50:95. Registrar coarse e refinada na mesma coorte. Exportar probabilidades, máscaras, metadados por patch e auditoria de cobertura/hashes. O teste não escolhe loss, entrada ou checkpoint.

## Execução, verificação e acompanhamento

As fontes/configurações/manifestos/entradas de treino e validação são congelados e verificados por hash. Hashes de teste são carregados do manifesto de referência e só conferidos com os arrays depois da seleção e do treinamento completo. A execução é sequencial na GPU; checkpoints de produção permitem retomada na fronteira de época com RNG, sampler, otimizador, scheduler, scaler e melhor estado.

O preflight de produção testa todas as16 combinações: forward/backward, finitude das losses/gradientes, gradientes espectrais positivos, equivalência inicial RGB e inferência nativa com logging. Antes dele, um smoke separado executou a cadeia completa com3 patches de treino e1 de validação/teste por entrada; seus resultados não participam da seleção real.

Passaram74 testes CPU, incluindo expansão/normalização, seis heads, void, ranking, bloqueio de teste, revalidação de teste salvo e retomada com pesos/RNG idênticos. A revisão independente verificou a arquitetura e o protocolo e apontou um retorno em cache sem reauditoria; ele foi corrigido e seu teste de regressão passou. O smoke completo real em GPU teve exportações e auditorias válidas nas duas entradas.

- [Configuração de produção](../../configs/cascadepsp_loss_experiment.json).
- [Fila e estado](../../runs/cascadepsp_losses_20261101/pipeline_status.json).
- [Log geral](../../runs/cascadepsp_losses_20261101/pipeline.log).
- [Preflight e tempos medidos](../../runs/cascadepsp_losses_20261101/preflight.json).
- [Resultados da triagem](../../runs/cascadepsp_losses_20261101/README.md), após os16 candidatos.
- [Seleção por validação](../../runs/cascadepsp_losses_20261101/selection.json).
- [Métricas finais](../../runs/cascadepsp_losses_20261101/final_results.json), após os treinos completos/testes.
- TensorBoard: http://localhost:6007, prefixo `cascadepsp_losses`; grupos `preflight`, `trials` e `full`.

Artefatos no SSD em `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascadepsp_losses_20261101/`, com link na pasta `runs/`. O log registra perdas/componentes, métricas, LR, passos AMP ignorados e painéis RGB/coarse/refinada/GT/probabilidade/erros. Dez bandas são exibidas em RGB nas figuras.

A campanha real foi iniciada às21h17 BRT de01/11/2026. As16 combinações do preflight de produção passaram, com pico de memória de1,97GiB. Estimativa inicial:60–90min para a triagem e150–210min para a fila inteira, podendo terminar antes por early stopping. Os tempos e estados ficam em `launch.json` e nos históricos de cada candidato; previsão será ajustada pelos tempos medidos.

Às22h07, foi ativada uma [otimização de I/O com staging nativo](CASCADEPSP_PERFORMANCE.md), autorizada pelo usuário para preservar a triagem. Fontes científicas, configurações, batches e fila permaneceram iguais; o controlador tem proveniência própria e transfere apenas saídas de etapas concluídas.

Para retomar a fila, mantendo os estágios já concluídos:

```bash
docker exec -d pastis-median-campaign /bin/bash -lc 'exec env TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=4 /opt/venv/bin/python -u /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascadepsp_losses_20261101/code/scripts/run_cascadepsp_loss_experiment.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascadepsp_losses_20261101 >> /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascadepsp_losses_20261101/pipeline.log 2>&1'
```
