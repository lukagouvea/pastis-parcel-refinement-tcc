# SegRefiner sintético → OOF: resultado final

Concluído em 2026-11-04T05:47:07.236965-03:00. Duração: 13.33 h. Teste: 496 patches; auditoria válida.

Pré-treino: 5 épocas, 58.200 exposições sintéticas; melhor época 1. Ajuste OOF: 17 épocas, early stopping; melhor época 0, preservando os pesos sintéticos. O encoder foi parcialmente descongelado após a época 5, sem superar a inicialização pelo critério de validação.

| Métrica | HRNet coarse | SegRefiner | Diferença (p.p.) |
| --- | ---: | ---: | ---: |
| IoU | 72.014% | 72.036% | +0.022 |
| Boundary IoU | 73.513% | 73.476% | -0.036 |
| Recall | 85.750% | 85.778% | +0.028 |
| Precision | 81.804% | 81.807% | +0.003 |
| AP50 | 37.036% | 34.350% | -2.686 |
| AR50 | 45.477% | 45.831% | +0.355 |

GTC (menor é melhor): 0.290802 → 0.290359.

Foram alterados 8,654 de 7,300,541 pixels válidos (0.1185%): 4,701 corrigidos e 3,953 prejudicados.

## Diagnóstico da confiança

AP50 recalculado sobre as saídas já salvas, com a mesma definição histórica e exclusão de void. A reprodução das duas métricas oficiais foi conferida numericamente.

| Máscara | Scores | AP50 |
| --- | --- | ---: |
| Coarse | Coarse | 37.036% |
| Refinada | Refinados | 34.350% |
| Refinada | Coarse | 37.276% |
| Coarse | Refinados | 34.028% |

A máscara refinada com scores coarse atinge AP50 37,276%, contra 34,350% com os scores próprios do SegRefiner. Isso indica que a queda observada de AP está principalmente associada aos scores de confiança. O cruzamento é diagnóstico; o resultado oficial continua 34,350%.

## Interpretação

O pré-treino elevou o IoU de validação do refinador original de 66,347% para 71,403%, mas a própria coarse já obtinha 71,393%. O modelo selecionado reproduz quase toda a coarse, com correções pequenas. Não houve ganho relevante sobre a HRNet nesta configuração, e o ajuste OOF não acrescentou melhora ao checkpoint sintético.

Uma execução e uma seed não estabelecem efeito geral. Sem controle completo OOF-only com BCE e orçamento equivalente, não se atribui causalmente a diferença em relação às campanhas anteriores ao pré-treino sintético. Nenhum modelo adicional foi treinado ou selecionado usando este diagnóstico de teste.

Fontes: `pipeline_status.json`, `summary.json`, históricos das duas etapas e `oof/test/{metrics,provenance_audit}.json`. Dados consolidados em `reports/segrefiner_synthetic_oof_results_20261104.json`.
