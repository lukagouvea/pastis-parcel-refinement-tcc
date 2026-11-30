Auditoria de armazenamento — 06/11/2026

Raiz física: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031`.
Nenhum artefato da campanha foi excluído ou alterado. Inventário sem seguir links simbólicos; 263.937 arquivos, 179,163 GiB alocados. O total por inodes únicos coincide: não há economia aparente causada por contar hardlinks duas vezes. Unidades em GiB (2^30 bytes).

| Categoria | Quantidade | GiB |
|---|---:|---:|
| last_checkpoint.pt | 108 | 129,223 |
| best_model.pth | 102 | 33,905 |
| best_checkpoint.pt | 10 | 2,630 |
| last_model.pth | 2 | 0,884 |
| Arrays .npy | 216.275 | 11,370 |
| TensorBoard | 412 | 0,638 |
| Demais arquivos | — | 0,513 |

Causa principal: os treinadores sobrescrevem um checkpoint de retomada por execução, mas o conservam ao terminar. Não há uma coleção de checkpoints por época. Cada retomada contém modelo atual, melhor modelo, otimizador, scheduler, scaler, RNG e histórico. Um SegRefiner com AdamW costuma manter cerca de 1,52 GiB de retomada além de 0,44 GiB de melhores pesos. O total cresce com o número de candidatos, pilotos e testes de preparação.

Recomendação principal: remover last_checkpoint.pt somente das execuções encerradas que não precisarão ser retomadas ou usadas para recuperar pesos de outra época. Preservar best_model.pth/best_checkpoint.pt, pesos finais específicos, fontes congeladas, configurações, manifestos, métricas, históricos, seleção e proveniência. Economia potencial máxima dessa categoria: 129,223 GiB; pasta restante: aproximadamente 49,94 GiB.

107 arquivos de retomada (128,339 GiB) possuem pesos separados e summary.json, training_summary.json ou completion.json no mesmo diretório. Isso é uma triagem por presença de arquivos, não uma validação dos pesos nem de todas as dependências. O arquivo restante (0,884 GiB) está em checkpoint_selection_ap_ar_20261102, tentativa que falhou; não descartar automaticamente como execução concluída. A lista detalhada está no CSV adjacente.

Exceções e dependências:

- scripts/run_cascade_loss_reselection.py pode carregar last_checkpoint.pt para recuperar a época selecionada quando ela difere de best_epoch. Antes de remover, confirmar que o peso selecionado já foi exportado e que a reexecução dessa seleção não será necessária.
- Preservar os dois last_model.pth do experimento agnóstico: eles são pesos de inferência da última época e fazem parte da comparação com best_model.pth.
- .checkpoint_archive não é uma cópia descartável: trials/full usam links simbólicos para esse diretório. Excluí-lo integralmente quebraria caminhos canônicos de resultados e pesos.
- Preservar máscaras, probabilidades e proveniência HRNet OOF: os refinadores carregam masks/<patch>.npy e probabilities/<patch>.npy. Não aplicar limpeza genérica de .npy.
- As filas consultadas estão completed ou failed. Na consulta de processos não apareceu treino desses modelos; apareceu TensorBoard. Conferir novamente antes de uma futura exclusão.

Limpeza adicional: preflight e smoke somam 29,24 GiB, incluindo 21,97 GiB de retomadas já contabilizados acima. Os melhores pesos desses testes somam mais 7,187 GiB. São candidatos adicionais se não houver dependências ativas; não somar 29,24 GiB aos 129,223 GiB. Algumas configurações de smoke apontam para o preflight. Preservar fontes, configurações e relatórios desses testes mesmo se os pesos forem descartados.

Melhores pesos dos candidatos de produção ocupam espaço relevante, mas removê-los elimina a possibilidade de inferência e comparação sem retreinar. Preservá-los nesta primeira limpeza. TensorBoard é pequeno e não justifica perder as curvas e imagens para economizar 0,638 GiB.

Para novas execuções, a política sugerida é manter retomadas durante o treino e liberá-las após conclusão, validação do peso selecionado e fechamento das etapas dependentes. Manter o estado completo apenas quando houver intenção de continuar o treino. Esta auditoria não modifica treinadores nem snapshots existentes.

Maiores campanhas:

| Pasta | GiB |
|---|---:|
| cascadepsp_losses_20261101 | 23.628 |
| segrefiner_synthetic_search_20261104 | 22.421 |
| cascade_losses_ap_ar_fresh_20261102 | 20.963 |
| cascade_synthetic_counts_20261104 | 13.337 |
| cascade_gdl_augmentation_20261102_v2 | 10.481 |
| segrefiner_delineation_pilot_20261101 | 10.020 |
| delineation_pilot_preflight_20261101 | 9.809 |
| hrnet_median_oof_20261031 | 9.045 |
| preflight | 8.606 |
| segrefiner_agnostic_es_vs60_20261105 | 8.186 |
| segrefiner_texture_pilot_20261101 | 6.014 |
| segrefiner_synthetic_oof_20261103 | 4.188 |
