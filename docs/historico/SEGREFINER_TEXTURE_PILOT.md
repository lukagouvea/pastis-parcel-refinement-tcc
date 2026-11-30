# Triagem curta do peso de textura

Solicitada em 01/11/2026 após a campanha com mediana. Objetivo: comparar `BCE + alpha × textura`, com alpha 5 (controle), 1 e 0, por um custo próximo de uma hora para as três variantes.

O custo dominante observado era a avaliação nativa de treino/validação: aproximadamente 27 minutos por época, contra 2min20 de atualização dos pesos. Portanto, esta triagem mantém os 1.455 patches de treino e reduz épocas e avaliações, preservando a diversidade de treino.

## Protocolo

- Mesma HRNet OOF mediana, imagens RGB medianas e pesos SegRefiner-LR iniciais da campanha anterior.
- Três épocas por variante. Mesmos 1.455 patches de treino, batch 3, seed 42, augmentation, AdamW, learning rates, loss de BCE, tratamento de void, seis passos de inferência e proteção de coarse vazia.
- Varia apenas o coeficiente de textura entre os candidatos. O número de épocas e o subconjunto de avaliação são comuns aos três.
- Encoder permanece no estágio decoder durante as três épocas, como no início da campanha original; não testar descongelamento ou outra LR ao mesmo tempo.
- Subconjunto fixo de 64 patches, selecionado somente no fold 4 por área da coarse e seed, para validação por época e seleção do checkpoint pelo critério anterior: 0,5 × (IoU + Boundary IoU).
- Não executar a avaliação nativa de todo o treino a cada época. Registrar as losses dos batches e suas componentes.
- Avaliar o checkpoint selecionado de cada candidato nos 482 patches de validação completos, uma vez ao final. Essas métricas são de validação para triagem, não resultados finais de teste.
- Não abrir as máscaras, imagens, alvos ou resultados dos 496 patches de teste nesta busca. Não selecionar variantes com base no teste.
- Não iniciar automaticamente um treinamento longo do candidato vencedor.

## Diagnóstico adicional sem nova inferência

Usando as máscaras e probabilidades já calculadas na validação completa, calcular AP50 com quatro combinações: máscara coarse/score coarse, máscara refinada/score coarse, máscara coarse/score refinado e máscara refinada/score refinado. Isso separa o efeito da geometria da máscara do efeito da ordenação das confianças. Também registrar pixels alterados válidos e métricas por tamanho.

O resultado é uma triagem inicial: diferenças pequenas ou ausência de ganho em três épocas não provam equivalência nem descartam efeitos que precisem de mais adaptação. Comparações de loss total entre valores de alpha têm escalas diferentes; a escolha será orientada pelas métricas de validação, com BCE e textura registradas separadamente.

## Implementação e validação

- [x] Testar seleção reprodutível de validação, separação geográfica e diagnóstico de confiança.
- [x] Implementar runner curto isolado com fontes, subconjuntos e configurações congelados.
- [x] Validar um ciclo funcional com pesos reais e revisar o código.
- [x] Enfileirar os três candidatos; a previsão inicial será refinada pelos tempos medidos.

Passaram 43 testes em CPU e uma revisão independente. O ciclo funcional GPU treinou, selecionou checkpoint, confirmou a validação completa e exportou o diagnóstico de confiança em uma campanha separada, sem criar saída de teste.

## Acompanhamento

- Configuração: [configs/segrefiner_texture_pilot.json](../../configs/segrefiner_texture_pilot.json).
- [Estado da fila](../../runs/segrefiner_texture_pilot_20261101/pipeline_status.json).
- [Log geral](../../runs/segrefiner_texture_pilot_20261101/pilot.log).
- [Relatório parcial/final](../../runs/segrefiner_texture_pilot_20261101/README.md), criado após a primeira confirmação completa.
- TensorBoard: **http://localhost:6007**, prefixo `texture_pilot`.

Os artefatos ficam no SSD em `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_texture_pilot_20261101/`, com link na pasta `runs/`.

Cada pasta `texture_5`, `texture_1` e `texture_0` contém configuração, histórico, progresso, último checkpoint e melhor checkpoint. A confirmação fica em `validation_full/`, com métricas, máscaras, probabilidades e diagnóstico por patch. O resumo compara os três candidatos na mesma validação completa, sem agregar variantes como se fossem folds.

A previsão inicial é **50–60 minutos para a fila inteira**, não por candidato. São aproximadamente 3 × 3 atualizações de época e 3 confirmações completas da validação. A triagem deixa de gastar os cerca de 20 minutos de avaliação nativa de todo o treino em cada época.

Para retomar uma interrupção, sem alterar configurações ou repetir etapas concluídas:

```bash
docker exec -d pastis-median-campaign /bin/bash -lc 'exec env TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=4 /opt/venv/bin/python -u /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_texture_pilot_20261101/code/scripts/run_segrefiner_texture_pilot.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_texture_pilot_20261101 >> /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_texture_pilot_20261101/pilot.log 2>&1'
```
