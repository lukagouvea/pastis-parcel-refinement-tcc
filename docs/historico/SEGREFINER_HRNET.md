# SegRefiner sobre HRNet OOF — protocolo e implementação

## Decisões confirmadas

- Coarses: as 2.433 máscaras HRNet OOF auditadas em `runs/hrnet_first_timestamp_oof_20261029/coarse/official_out_of_fold/`.
- Uma divisão geográfica fixa: folds 1–3 para treino (1.455 patches), fold 4 para validação (482), fold 5 para teste (496). Sem validação cruzada dos refinadores.
- RGB do primeiro timestamp, correspondente à entrada usada pela HRNet.
- Refinamento binário: crop `1`, background e margem `0`. Void é identificado pelo alvo preservado da HRNet e ignorado nas métricas e na loss.
- Sem bypass de 512 pixels: toda coarse não vazia passa pela rede, inclusive áreas de 1 a 511 pixels.
- Coarses completamente vazias permanecem vazias e entram nas métricas, conforme confirmação do usuário. Há quatro na validação e uma no teste; nenhuma no treino.

O alvo binário é derivado de `inputs/targets/<id>.npy` da HRNet: classe 1 positiva, classes 0/2 negativas e classe 19 inválida. Não se recupera crop nos pixels previamente definidos como margem.

## Referência histórica

Foram examinados `../pastis-refinement/SEGREFINER_FINETUNE.md`, `SEGREFINER_UNETS.md`, `scripts/finetune_segrefiner.py`, `src/pastis_refinement/segrefiner_ft/` e `segrefiner.py`. As campanhas antigas usavam RGB mediano, milho como positivo, cinco rotações geográficas e bypass de área 512. Esta variante mantém o refinador LR pré-treinado e sua base de otimização, com as diferenças acima.

Configuração histórica reutilizada: recorte definido exclusivamente pela coarse, margem de 20 pixels, redimensionamento a 256×256, RGB P2–P98 e normalização ImageNet; inferência devolvida a 128×128. Seis passos de difusão. Augmentation no treino: rotações múltiplas de 90° e flip horizontal, compartilhados entre imagem, coarse, alvo e validade.

AdamW: learning rate 1e-5 para denoiser e 1e-6 para encoder, weight decay zero, clipping de gradiente em 1. Loss BCE + 5 × textura Sobel, ignorando void e sua vizinhança no termo de textura. Até 30 épocas, batch 3, seed 42. Encoder começa congelado, com descongelamento dos últimos seis blocos após estagnação. ReduceLROnPlateau reduz LR por fator 0,5, paciência 2 e mínimo 1e-7. Early stopping com paciência 12. Checkpoint escolhido por 0,5 × (IoU + Boundary IoU) de validação; teste somente depois da seleção.

As funções locais de difusão/UNet e otimização histórica são reutilizadas em cópias separadas, com procedência e licença. Campanhas anteriores e fontes congeladas da HRNet permanecem preservadas.

## Plano de implementação

- [x] Testar e implementar leitura da coarse binária, alvo/void e RGB do primeiro timestamp com verificação OOF por patch.
- [x] Testar recorte e transformações conjuntas, incluindo a proteção de máscara vazia.
- [x] Adaptar o modelo LR para retornar máscara e probabilidade nativa sem limiar de área.
- [x] Preparar configuração e manifesto da divisão única, inicialização e hashes.
- [x] Implementar treino retomável, validação nativa, TensorBoard e avaliação final separada, com IoU, GTC, Recall, Precision, AP50/AR50 e faixas pequena/média.
- [x] Executar testes e um ciclo curto com pesos reais; submeter o código a revisão antes de preparar um treinamento completo.

Verificações prioritárias: uma coarse de 1 pixel realmente atravessa a rede; vazias entram nas métricas; predições em void não mudam resultados; validação/teste não recebem augmentation; todos os patches permanecem no split; seleção de recorte não usa GT; retomada preserva otimizador, scheduler, estágio e RNG; teste não participa da seleção de checkpoint.

## Arquivos e situação

- Configuração: [configs/segrefiner_hrnet.json](../../configs/segrefiner_hrnet.json).
- Modelo, dados, métricas e treinamento: `parcel_segrefiner/`.
- Runner: `scripts/run_segrefiner_hrnet.py`.
- Campanha completa preparada: `runs/segrefiner_hrnet_split123_4_5_20261030/`.
- Teste funcional separado: `runs/segrefiner_hrnet_smoke_20261030/`.

O treinamento completo foi **iniciado em 30/10/2026 às 18:06, horário de São Paulo**, após solicitação do usuário. A campanha usa fontes/configuração/splits congelados e referências auditadas às 2.433 coarses. O estado atual é mantido em `status.json`, e a saída em `execution.log`. A execução registra primeiro a baseline pré-treinada de treino/validação e depois inicia o ajuste fino. O teste funcional separado usa três patches por fase, uma época e batch 1; seus resultados não são estimativas de desempenho do experimento.

Concluído em 31/10/2026 às 04:25, horário de São Paulo: early stopping na época 20, melhor checkpoint da época 8, teste em 496 patches e auditoria final válida. As métricas estão em `runs/segrefiner_hrnet_split123_4_5_20261030/test/metrics.json`. A nova variante com mediana temporal é documentada separadamente em [TEMPORAL_MEDIAN_EXPERIMENT.md](TEMPORAL_MEDIAN_EXPERIMENT.md).

Foram executados 30 testes unitários, um ciclo real de treino/validação/teste com pesos LR e uma verificação de batch 3 nos estágios decoder e late_encoder. O pico de memória alocada foi aproximadamente 4,95 GiB e 5,62 GiB, respectivamente, na RTX 5060. Os pesos desse teste de capacidade foram descartados; `preflight_gpu.json` registra as medições.

A revisão identificou que o CLI poderia usar fontes atuais ao verificar o snapshot congelado. Isso foi corrigido com encaminhamento obrigatório dos modos executáveis ao runner congelado, coberto por teste de regressão. Os pesos LR originais foram copiados para `checkpoints/refiners/segrefiner_lr_initial.pth`, com origem e SHA-256 registrados.

## Execução e retomada

No container existente, para treinar e depois avaliar o melhor checkpoint:

```bash
docker exec -d pastis-hrnet-campaign /bin/bash -lc 'exec env TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=4 /opt/venv/bin/python -u /workspace/pastis-parcel-refinement/scripts/run_segrefiner_hrnet.py run --run /workspace/pastis-parcel-refinement/runs/segrefiner_hrnet_split123_4_5_20261030 > /workspace/pastis-parcel-refinement/runs/segrefiner_hrnet_split123_4_5_20261030/execution.log 2>&1'
```

O mesmo comando retoma uma execução interrompida. O último checkpoint é a referência para época, pesos, melhor checkpoint, estágio de descongelamento, AdamW, scheduler, scaler, histórico e RNG. Modos `train` e `test` permitem executar as fases separadamente; `test` exige que o ajuste e a seleção do checkpoint tenham terminado. Uma trava protege a execução inteira contra escritores concorrentes.

Os arquivos de acompanhamento ficam na pasta real da campanha:

- `status.json`, `progress.json`, `history.json`, `baseline_metrics.json` e `training_summary.json`.
- `last_checkpoint.pt` para retomada e `best_model.pth` para teste.
- `tensorboard/{train,val,train_batches,test}/`, com loss total/BCE/textura, métricas coarse/refined, ganhos, AP50/AR50 por tamanho, learning rates, memória e painéis de predições.
- `test/{masks,probabilities,metadata}/`, `test/per_patch.csv`, `test/metrics.json` e `test/provenance_audit.json`.

A avaliação inclui todos os patches do split, sem selecionar pela presença de crop no GT ou na coarse. Em produção, 11 coarses de treino, 15 de validação e 18 de teste têm área entre 1 e 511 pixels e serão refinadas. As quatro vazias de validação e a vazia de teste permanecem na contagem das métricas.

A baseline pré-treinada é avaliada em treino/validação antes da primeira atualização e pode permanecer como melhor checkpoint se o ajuste não melhorar o critério. AP/AR mantêm o limiar IoU estritamente > 0,5 e as faixas all/pequeno/médio; a escolha de checkpoint continua usando apenas IoU e Boundary IoU de validação, como nas campanhas SegRefiner anteriores.

O TensorBoard já existente em **http://localhost:6006** também acompanha esta campanha: o alias `segrefiner_hrnet` dentro do diretório de logs da HRNet aponta para os logs próprios do SegRefiner. Isso permite consultar os dois experimentos na mesma interface, sem mover artefatos.
