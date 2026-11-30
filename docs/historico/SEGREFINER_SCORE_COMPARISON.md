# SegRefiner: comparação de scores com máscara fixa

Comparação autorizada em 04/11/2026 após o experimento sintético → OOF. Usa o melhor checkpoint sintético, selecionado na época 1, e somente os 482 patches do fold 4 de validação. Não treina parâmetros nem avalia novamente o fold 5.

## Hipótese e protocolo

O diagnóstico do experimento anterior mostrou AP50 34,350% com máscara/confiança do SegRefiner e 37,276% com a mesma máscara e confiança HRNet. Esses números vieram do teste anterior e motivam uma investigação exploratória na validação; não constituem uma nova confirmação independente.

Para cada patch, a inferência SegRefiner é executada uma única vez, com a mesma seed, arquitetura, normalização e configuração determinística do experimento original. A máscara binária permanece definida por `p_SegRefiner >= 0,5`. As cinco variantes usam:

`score(objeto) = média[alpha × p_HRNet + (1 − alpha) × p_SegRefiner]` nos pixels válidos do objeto refinado.

Alpha representa o peso HRNet e assume os valores fixos 0, 0,25, 0,5, 0,75 e 1. A mistura de probabilidades nunca é limiarizada para gerar outra máscara. A referência é a máscara coarse com seus próprios scores.

O AP50 segue a implementação histórica: componentes de conectividade 8, IoU estritamente > 0,5, void excluído e média por patch. As faixas all/small/medium mantêm seus filtros de área. Como as máscaras são as mesmas para todos os alphas, IoU, Boundary IoU, Recall, Precision, GTC e AR não mudam entre as cinco variantes refinadas.

Alpha é selecionado pelo maior AP50 médio de validação; empates exatos preferem o maior peso HRNet. O bootstrap pareado usa 2.000 reamostragens de patches e seed 42 para diferenças de AP. Seus intervalos são exploratórios: não capturam toda a dependência espacial nem corrigem a seleção entre alphas.

## Execução e integridade

- Configuração: [configs/segrefiner_score_comparison.json](../../configs/segrefiner_score_comparison.json).
- Scores e resumo: [parcel_segrefiner/scoring.py](../../parcel_segrefiner/scoring.py).
- Runner: [scripts/run_segrefiner_score_comparison.py](../../scripts/run_segrefiner_score_comparison.py).
- Artefatos: `runs/segrefiner_score_comparison_20261104`, no SSD das campanhas.

O runner copia as fontes originais de modelo/dados/métricas da campanha congelada, acrescentando somente o cálculo de scores e seu CLI. A preparação verifica o checkpoint selecionado contra o handoff sintético e confere hashes das entradas de validação. Cada predição nativa é salva com hashes e uma assinatura das fontes/entradas; retomadas reutilizam somente predições válidas e recalculam as métricas.

Ao final, a avaliação exige reproduzir as métricas originais de validação, tanto coarse quanto SegRefiner com seus próprios scores, com tolerância numérica de 1e-8. Essa checagem detecta alterações de dados, checkpoint ou inferência. Nenhuma variante altera a máscara para melhorar AP.

```bash
/opt/venv/bin/python -u /workspace/pastis-parcel-refinement/scripts/run_segrefiner_score_comparison.py prepare \
  --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_score_comparison_20261104 \
  --config /workspace/pastis-parcel-refinement/configs/segrefiner_score_comparison.json

/opt/venv/bin/python -u /workspace/pastis-parcel-refinement/scripts/run_segrefiner_score_comparison.py run \
  --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_score_comparison_20261104
```

`status.json`, `progress.json` e `execution.log` acompanham a execução. `validation/` contém máscaras/probabilidades/metadata; `per_patch.json`, `per_patch.csv`, `summary.json` e `validation/provenance_audit.json` documentam a comparação final. O modo `verify` verifica fontes e entradas; a leitura do cache durante `run` valida também hashes das predições.

## Verificação

Nove testes novos passaram antes da execução. A revisão independente não encontrou bloqueios e conferiu a equivalência dos endpoints e a invariância de AR em 100 patches aleatórios. Duas observações menores: os parâmetros de bootstrap fornecidos são válidos, mas sua validação ocorre no resumo final; o comando `verify` não audita sozinho as predições, cuja integridade é conferida em `run`.

A primeira execução da suíte completa esbarrou em quatro testes antigos de staging, pois o filesystem de `/tmp` tinha 4,9 GiB livres e o staging exige 5 GiB. Foram `test_atomic_archive_preserves_every_byte_and_records_hashes`, `test_failed_copy_verification_keeps_original_canonical_data`, `test_source_change_during_copy_is_not_published` e `test_restart_after_partial_cleanup_keeps_full_archive_manifest`. A suíte foi repetida com temporários no SSD, sem alterar o código ou os limites desses testes.

A comparação concluiu em 04/11/2026 às 10h50 BRT, com auditoria válida de 482 patches e reprodução da validação original. O [relatório final](../../reports/segrefiner_score_comparison_20261104.md) registra melhor AP50 de 34,743% com máscara SegRefiner e confiança exclusivamente HRNet, contra 34,373% da coarse e 31,407% com confiança própria. Ganho sobre a coarse: 0,370 p.p.; intervalo exploratório pareado de 95%: +0,185 a +0,548 p.p. As misturas ficaram praticamente empatadas, entre 34,733% e 34,740%.

Os sete testes antigos de staging passaram ao repetir no SSD real. As quatro falhas iniciais eram de espaço disponível. Tentativas intermediárias de adaptar TMPDIR esbarraram em limite de caminho de socket Unix e, com symlink, na premissa de caminho canônico de `test_process_check_handles_exit_and_pid_reuse`; isso não alterou os resultados científicos ou o código dos testes.

O ganho geral veio da faixa small; a faixa medium continua abaixo da coarse. IoU e Boundary IoU não se alteram entre variantes de score, e a geometria refinada continua muito próxima da coarse. A regra selecionada fica em `selected_scoring_policy.json` na campanha. Não houve novo treinamento nem avaliação do fold 5. Para confirmar generalização após esta seleção, será necessária outra divisão geográfica.
