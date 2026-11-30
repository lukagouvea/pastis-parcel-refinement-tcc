# SegRefiner — BCE versus BCE + Tanimoto

Comparação solicitada em 01/11/2026 após a triagem da textura. A pergunta é se acrescentar um objetivo de sobreposição melhora as máscaras refinadas, mantendo o problema binário e a arquitetura do SegRefiner.

## Loss

- Controle `bce`: BCE, textura com peso 0 e Tanimoto com peso 0.
- Candidato `bce_tanimoto`: BCE + 1 × Tanimoto com complemento, textura com peso 0.
- O coeficiente 1 é a hipótese inicial desta comparação, não um valor já otimizado no PASTIS.
- Para cada amostra, calcular `T(p,y) = (sum(p*y) + eps) / (sum(p² + y² - p*y) + eps)` e `L = 1 - (T(p,y) + T(1-p,1-y))/2`, com `eps = 1e-6`.
- Aplicar a máscara de validade ao foreground e ao complemento antes das reduções. O void não deve virar background supervisionado.
- Calcular em float32, por amostra, e fazer a média somente das amostras com pixels válidos. Um batch inteiramente void retorna zero diferenciável.
- A implementação mantém o alvo binário: crop = 1, background e margem = 0. Não acrescenta saídas de borda ou distância à arquitetura.

A Tanimoto com complemento segue as equações 3–4 da [ResUNet-a, Diakogiannis et al.](https://arxiv.org/html/1904.00592v3). A combinação com BCE é a adaptação proposta para esta ablação; ela não reproduz o treinamento multitarefa completo da ResUNet-a.

## Protocolo controlado

- HRNet OOF da mediana temporal e o mesmo RGB mediano da campanha anterior.
- Novos pesos iniciados no mesmo checkpoint original para cada candidato, seed 42.
- Todos os 1.455 patches dos folds 1–3 para treino; três épocas por candidato, encoder congelado no estágio decoder.
- Mesmo AdamW, learning rates, batch 3, augmentation, corrupção discreta e inferência de seis passos.
- Os mesmos 64 patches fixos do fold 4 para validação por época e seleção de checkpoint por `0,5 × (IoU + Boundary IoU)`.
- Uma confirmação do checkpoint selecionado nos 482 patches de validação completa, para cada candidato.
- Métricas: IoU, GTC, Recall, Precision, Boundary IoU, AP50 e AR50 all/small/medium; void excluído, margem como background.
- Sem bypass de 512 pixels; coarses vazias são mantidas e incluídas na avaliação.
- Diagnóstico de AP50 com máscara e confiança coarse/refinada e contagem de pixels alterados.
- Reexecutar o controle BCE para verificar a reprodução com o mesmo snapshot novo. Não abrir arrays do teste e não iniciar automaticamente treino longo.

## Artefatos e acompanhamento

Configuração: [configs/segrefiner_tanimoto_pilot.json](../../configs/segrefiner_tanimoto_pilot.json).

Os artefatos ficam em `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_tanimoto_pilot_20261101`, com link em `runs/segrefiner_tanimoto_pilot_20261101/`.

- [Estado da fila](../../runs/segrefiner_tanimoto_pilot_20261101/pipeline_status.json).
- [Log geral](../../runs/segrefiner_tanimoto_pilot_20261101/pilot.log).
- [Resultados parciais/finais](../../runs/segrefiner_tanimoto_pilot_20261101/README.md), após a primeira confirmação completa.
- TensorBoard: http://localhost:6007, prefixo `tanimoto_pilot`, candidatos `bce` e `bce_tanimoto`.

Logs incluem losses total, BCE, textura e Tanimoto, métricas por tamanho e painéis de RGB/coarse/refinada/GT/probabilidade/erros. Os dois candidatos registram também a Tanimoto sem peso, para comparação das componentes. A loss total tem escalas diferentes; selecionar pela validação, não pelo menor valor da loss total.

Cada candidato contém configuração, histórico, último/melhor checkpoint e `validation_full/` com métricas, máscaras, probabilidades e diagnóstico por patch. Fontes, configurações e entradas têm hashes de proveniência.

Estimativa inicial: **35–45 minutos para os dois candidatos juntos**, baseada nos 18–19 minutos medidos por candidato na triagem anterior. Três épocas permitem triagem, mas não confirmam desempenho de um treino longo nem substituem uma avaliação de teste independente.

## Verificação antes da execução

Passaram 52 testes em CPU, incluindo nove testes novos para a fórmula, void/gradientes, allvoid, precisão das reduções e candidatos. A revisão independente não identificou defeitos concretos importantes. O preflight GPU executou ambas as losses em três patches de treino e um de validação, verificando treinamento, validação nativa, máscaras/probabilidades exportadas, valores da loss e os três streams TensorBoard. O manifesto de produção foi comparado integralmente com a triagem anterior e é idêntico.

Para retomar uma interrupção:

```bash
docker exec -d pastis-median-campaign /bin/bash -lc 'exec env TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=4 /opt/venv/bin/python -u /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_tanimoto_pilot_20261101/code/scripts/run_segrefiner_texture_pilot.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_tanimoto_pilot_20261101 >> /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_tanimoto_pilot_20261101/pilot.log 2>&1'
```
