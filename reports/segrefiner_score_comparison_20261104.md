# SegRefiner: resultado da comparação de scores

Validação completa de 482 patches (fold 4), sem treino e sem nova avaliação de teste. Checkpoint sintético da época 1 congelado. Inferência e auditoria concluídas em 04/11/2026; tempo de avaliação: 5.91 minutos.

## Resultado principal

Melhor alpha numérico: 1, usando somente a confiança HRNet sobre os objetos refinados. AP50 34.743%, contra 34.373% da coarse: ganho de 0.370 ponto percentual. Em relação aos scores próprios do SegRefiner, recupera 3.336 p.p.

| Máscara | Peso HRNet no score | AP50 | AR50 | Δ AP50 vs. coarse (p.p.) |
| --- | ---: | ---: | ---: | ---: |
| HRNet coarse | 100% | 34.373% | 42.554% | — |
| SegRefiner fixa | 0% | 31.407% | 43.099% | -2.965 |
| SegRefiner fixa | 25% | 34.733% | 43.099% | +0.360 |
| SegRefiner fixa | 50% | 34.734% | 43.099% | +0.361 |
| SegRefiner fixa | 75% | 34.740% | 43.099% | +0.367 |
| SegRefiner fixa | 100% | 34.743% | 43.099% | +0.370 |

Intervalo exploratório de 95% do ganho de AP50, por bootstrap pareado de patches: [+0.185, +0.548] p.p. A reamostragem não considera toda a dependência geográfica nem corrige a seleção de alpha. A diferença entre os pesos mistos e alpha 1 é muito pequena; não se demonstrou superioridade estatística de alpha 1 sobre as misturas.

## Tamanho dos objetos

| Faixa | AP50 coarse | AP50 refinada + score HRNet | AR50 coarse | AR50 refinada |
| --- | ---: | ---: | ---: | ---: |
| all | 34.373% | 34.743% | 42.554% | 43.099% |
| small | 33.820% | 34.147% | 41.688% | 42.229% |
| medium | 16.585% | 16.370% | 18.219% | 17.887% |

O ganho geral concentra-se na faixa small. Na faixa medium, AP50 e AR50 continuam abaixo da coarse.

## Geometria e verificações

IoU coarse → refinada: 71.393% → 71.403%. Boundary IoU: 74.179% → 74.141%. GTC: 0.304226 → 0.302717.
As cinco variantes compartilham exatamente as mesmas máscaras. Mudaram 7197 de 7120106 pixels válidos em relação à coarse (0.1011%). Foram preservadas 3 coarses vazias; 6 máscaras pequenas foram refinadas sem bypass.

As métricas coarse e SegRefiner com confiança própria reproduziram a validação original dentro da tolerância 1e-8. A auditoria registra 482 predições e seus hashes, vinculados ao checkpoint e às fontes.

Nove testes novos passaram. A suíte completa inicial teve quatro falhas ambientais de staging (142/146 passaram); os sete testes de staging passaram ao repetir no SSD com espaço suficiente. Os casos inicialmente afetados foram `test_atomic_archive_preserves_every_byte_and_records_hashes`, `test_failed_copy_verification_keeps_original_canonical_data`, `test_source_change_during_copy_is_not_published` e `test_restart_after_partial_cleanup_keeps_full_archive_manifest`. Uma tentativa intermediária com alias de temporário afetou `test_process_check_handles_exit_and_pid_reuse`; não houve alteração no código desses testes ou em produção.

## Decisão e próximos passos

Adotar como referência exploratória a variante com máscara sintética SegRefiner e score HRNet. Não substituir silenciosamente as métricas históricas do SegRefiner isolado: esta é uma variante com duas fontes. O novo score recupera a perda de ordenação, mas o ganho geométrico permanece mínimo.

Um head de confiança adicional pode ser adiado: a confiança HRNet já recupera o AP nesta rodada. O próximo experimento de treinamento deve comparar a referência congelada com ajustes curtos de LR menor e mistura sintético/OOF, medindo AP50 com score HRNet e acompanhando contornos e a faixa medium. Esta execução não iniciou esses treinamentos.

Como o teste anterior motivou a hipótese e esta comparação seleciona alpha na validação, os ganhos permanecem exploratórios; confirmar em outra divisão geográfica antes de afirmar generalização.

Artefatos: `summary.json`, `per_patch.{json,csv}`, `selected_scoring_policy.json` e `validation/provenance_audit.json` em `runs/segrefiner_score_comparison_20261104`. O JSON consolidado está em `reports/segrefiner_score_comparison_20261104.json`.
