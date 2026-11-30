# CascadePSP: quantidade de coarses sintéticas por patch

Experimento solicitado em 04/11/2026 para reutilizar a geração sintética do SegRefiner no CascadePSP e comparar quantidades de coarses em RGB e dez bandas.

## Comparação com orçamento igual

Cada candidato recebe 16 apresentações por patch por época. Isso mantém igual o número planejado de batches e evita confundir diversidade de máscaras com mais tempo de otimização.

| Coarses por patch/época | Apresentações de cada coarse | Entrada |
| --- | ---: | --- |
| 1 sintética | 16 | RGB e dez bandas |
| 4 sintéticas | 4 | RGB e dez bandas |
| 8 sintéticas | 2 | RGB e dez bandas |
| 16 sintéticas | 1 | RGB e dez bandas |
| 1 OOF real, controle | 16 | RGB e dez bandas |

Total: **dez candidatos**, três épocas cada. Treino em 1.455 patches, 23.280 apresentações/época e 5.820 batches de quatro; 69.840 apresentações e 17.460 batches previstos por candidato. Os passos efetivamente executados e os pulados pelo AMP são reportados separadamente. Batches all-void também não produzem update.

O pool é regenerado por época, como no SegRefiner. Os parâmetros seed/época/patch/réplica e as máscaras são reutilizados diretamente de `SyntheticCoarseDataset.native`, sem reimplementar as corrupções. Pool menor reutiliza suas amostras de maneira uniforme; elas recebem augmentations geométricas nas apresentações. Sorteios diferentes podem produzir máscaras iguais, sobretudo com identidade e patches sem crop; a quantidade é de amostras geradas, não uma garantia de unicidade.

## Dados e treinamento

- Folds 1–3 no treino; validação real fold 4, com 64 patches fixos por época e confirmação dos melhores pesos nos 482 patches completos. Fold 5 preservado.
- RGB mediano ou dez bandas medianas, mesma normalização e expansão espectral Cascade existentes. Todos os candidatos reiniciam nos pesos originais CascadePSP; não continuam de um ajuste anterior.
- Binário: parcela = 1, background/margem = 0; void ignorado. Mesmas corrupções do SegRefiner, incluindo 10% de identidade, erosão, dilatação, deslocamento, buracos, blobs, baixa resolução e deformação elástica.
- CascadePSP usa patches nativos 128×128 e máscaras de entrada em −1/+1. Diferentemente da inferência SegRefiner, a inferência Cascade existente processa também coarses vazias. Esse comportamento é preservado, com inclusão nas métricas.
- BCE média das seis saídas, Adam LR 2,25e-4 e weight decay 1e-4, batch 4, AMP com escala inicial 1024, clipping 1, seed 42. Todos os parâmetros treinam. Rot90 e flips horizontal/vertical compartilhados entre imagem, coarse, alvo e validade; fotometria desativada para isolar o efeito do pool.
- Mesma ordem de patches e sorteios de augmentation para todos os candidatos, inclusive RGB/dez bandas; o RNG é reinicializado depois da construção/expansão do modelo.
- Seleção por AP50 da máscara refinada com score HRNet na validação proxy, incluindo época zero. Reportar também confiança própria, AP/AR por tamanho, IoU, Boundary IoU, GTC, Recall e Precision. O score híbrido não altera a máscara ou seu limiar 0,5.

Os controles OOF recebem o mesmo orçamento de apresentações que os sintéticos. A comparação mede o efeito da diversidade com esse orçamento fixo; não determina o menor custo necessário para cada pool. A seleção em proxy pode escolher outra época daquela que seria escolhida pela validação completa em todas as épocas.

## Fila e execução

Configuração: [configs/cascade_synthetic_counts.json](../../configs/cascade_synthetic_counts.json). Dataset/protocolo: `parcel_cascade/synthetic.py`; integração opt-in no engine Cascade. CLI: `scripts/run_cascade_synthetic_counts.py`.

Campanha: [runs/cascade_synthetic_counts_20261104](../../runs/cascade_synthetic_counts_20261104), no SSD. A configuração, os splits, a fila, as fontes e os hashes das entradas de treino/validação foram congelados. Defaults e snapshots das campanhas anteriores permanecem preservados.

O controlador aguarda a fila `segrefiner_synthetic_search_20261104` concluir e seu processo encerrar, verificando a assinatura da fila e o resumo final. Essa etapa usa apenas biblioteca padrão e não importa Torch ou inicializa CUDA. Falha da dependência impede início automático da nova fila.

Depois da liberação, roda um preflight GPU obrigatório com pesos reais, batch 4 e coarses sintéticas, usando quatro patches distintos. Ele verifica equivalência inicial RGB/dez bandas nas seis saídas, loss/gradientes finitos, updates no modelo e nas sete bandas adicionais, além de uma inferência de validação. Somente depois de passar inicia os dez treinamentos.

```bash
/opt/venv/bin/python -u /workspace/pastis-parcel-refinement/scripts/run_cascade_synthetic_counts.py prepare \
  --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_synthetic_counts_20261104 \
  --config /workspace/pastis-parcel-refinement/configs/cascade_synthetic_counts.json

/opt/venv/bin/python -u /workspace/pastis-parcel-refinement/scripts/run_cascade_synthetic_counts.py run \
  --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_synthetic_counts_20261104
```

Comandos para o container `pastis-median-campaign`. `run` retoma a fila; os modos executáveis sempre usam o código congelado. Uma trava impede controladores ou etapas GPU concorrentes nesta campanha. O checkpoint de retomada preserva pesos/BatchNorm, Adam, scheduler, scaler, RNG, step e época. Uma época interrompida é repetida a partir da anterior.

Cada candidato tem máscaras/probabilidades/metadata de validação, métricas e auditoria vinculadas ao checkpoint. O resumo/configuração são selados em `completion.json`; retomada e consolidação revalidam os hashes e o AP usado no ranking. Certificado GPU só é publicado como aprovado depois de validado, permitindo retentar um preflight interrompido ou inválido.

## Verificação e situação

**161 testes CPU passaram**, com CUDA invisível para preservar o SegRefiner em execução. Os testes verificam igualdade das máscaras com o gerador SegRefiner, pools/número de apresentações, pareamento RGB/dez bandas, void/folds, retomada bit a bit incluindo BatchNorm, selagem de resumo, espera pelo produtor e importação leve do controlador. A revisão independente não encontrou bloqueios após reforçar a validação de update NaN do certificado. As observações sobre passos AMP e publicação do certificado também foram atendidas.

Evidências da preparação: [reports/cascade_synthetic_counts_preparation_20261104.json](../../reports/cascade_synthetic_counts_preparation_20261104.json). Após o término do SegRefiner, o preflight GPU passou em RGB/dez bandas, incluindo equivalência das seis saídas e updates nas sete bandas extras. Os dez treinamentos concluíram em 05/11/2026 às 08h28 BRT, após 7h16 de execução, além da espera pela GPU.

O melhor AP50 com score HRNet foi **34,759% com RGB e quatro coarses**, checkpoint da época 2 após três épocas treinadas. Nas dez bandas, o melhor foi **34,725% com 16 coarses**, época 1. A coarse HRNet tinha 34,373%. Os controles OOF de mesmo orçamento ficaram em 32,038% (RGB) e 31,645% (dez bandas). Não houve aumento monotônico de desempenho com o número de coarses; todos os Cascade desta grade tiveram IoU inferior à coarse. O melhor RGB teve IoU 71,277%, contra 71,393% da HRNet.

Os candidatos tiveram zero ou um passo AMP pulado, cinco no total dos 174.600 batches previstos. Os selos e auditorias dos 482 patches por candidato foram conferidos. O [relatório conjunto final](../../reports/synthetic_refiners_final_20261105.md) registra métricas, controles e diferenças pareadas. Não houve nova avaliação do fold 5.

Acompanhar `controller_status.json` durante a espera e `pipeline_status.json`, `logs/`, `summary.json` e `README.md` depois do início. TensorBoard: http://localhost:6007, grupo `cascade_synthetic_counts_20261104`, que recebe eventos quando o preflight/treino começa.

Estimativa inicial de execução: **8–10 horas após a liberação da GPU**, extrapolada dos 52–65 segundos de otimização por época do Cascade anterior com uma apresentação por patch, agora com 16 apresentações. Os tempos serão atualizados pela execução real.

Os resultados são exploratórios de validação. Como as hipóteses foram orientadas pelos experimentos anteriores, uma confirmação de generalização exige outra divisão geográfica. Nenhuma nova avaliação do fold 5 faz parte desta fila.
