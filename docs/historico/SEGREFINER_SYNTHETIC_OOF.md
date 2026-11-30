# SegRefiner: corrupções sintéticas e ajuste OOF

A campanha solicitada em 03/11/2026 acrescenta adaptação sintética no PASTIS antes do ajuste com erros reais da HRNet. Parte dos pesos LR originais, usa RGB mediano e BCE sem textura. O objetivo é testar se maior exposição a erros de máscara ensina correções úteis antes do ajuste à distribuição OOF real.

## Protocolo

Os folds geográficos permanecem 1–3 no treino (1.455 patches), 4 na validação (482) e 5 no teste (496). Os alvos são parcela = 1, background/margem = 0; void permanece ignorado. Coarses vazias são preservadas na inferência e entram nas métricas; não há bypass por área.

1. **Pré-treino sintético:** até 5 épocas, 8 réplicas por patch em cada época, 11.640 amostras/época e até 58.200 exposições. As máscaras são geradas online a partir dos GTs de treino, com erosão/dilatação de 1–4 pixels, deslocamento de até 4 pixels, 1–4 buracos/blobs de raio 1–8, redução de resolução por fator 2/4/8 ou deformação elástica suave. Cada amostra recebe uma operação sorteada; 10% usam identidade. Os sorteios dependem da seed, época, patch e réplica.
2. **Ajuste OOF:** até 30 épocas, com as coarses HRNet OOF reais auditadas, uma amostra por patch por época. A inicialização é o melhor checkpoint da primeira etapa. AdamW, scheduler, controle de estágio e early stopping recomeçam; somente os pesos passam entre etapas.
3. **Teste:** somente após a seleção da segunda etapa, sobre os 496 patches reservados.

As duas etapas selecionam pesos pela média de IoU e Boundary IoU na validação OOF real completa; incluem a inicialização como candidata da época zero. Portanto, se o pré-treino sintético não melhorar esse critério, a segunda etapa pode começar dos pesos originais selecionados na época zero. Treino sintético não é usado para medir desempenho nem selecionar parâmetros de corrupção.

Configuração comum: seed 42, crop 256, padding 20, batch 3, AMP, AdamW LR 1e-5 no decoder e 1e-6 no encoder, sem weight decay, clipping 1.0, encoder inicialmente congelado, rot90 e flip compartilhados. Mantém a normalização RGB, seis passos de difusão e o controlador de descongelamento/early stopping existente. A validação completa de treino usa coarses reais, inclusive durante a primeira etapa.

O orçamento e a distribuição das corrupções são escolhas iniciais desta implementação. O experimento não pressupõe que aumentar a quantidade sintética vá melhorar as métricas.

## Execução e artefatos

Configuração: [configs/segrefiner_synthetic_oof.json](../../configs/segrefiner_synthetic_oof.json). Smoke separado: [configs/segrefiner_synthetic_oof_smoke.json](../../configs/segrefiner_synthetic_oof_smoke.json), uma época por etapa, três patches por split, duas réplicas sintéticas e mesmo crop/batch de produção. As métricas do smoke servem apenas para verificar execução.

O runner [scripts/run_segrefiner_curriculum.py](../../scripts/run_segrefiner_curriculum.py) oferece `prepare`, `verify` e `run`. Exemplo no container existente:

```bash
/opt/venv/bin/python -u /workspace/pastis-parcel-refinement/scripts/run_segrefiner_curriculum.py prepare \
  --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_synthetic_oof_20261103 \
  --config /workspace/pastis-parcel-refinement/configs/segrefiner_synthetic_oof.json

/opt/venv/bin/python -u /workspace/pastis-parcel-refinement/scripts/run_segrefiner_curriculum.py run \
  --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_synthetic_oof_20261103
```

`run` também retoma a sequência. Cada etapa preserva seu último checkpoint com RNG, otimizador e scheduler. A fila usa trava exclusiva, chama fontes congeladas e interrompe a sequência em caso de falha.

Os artefatos ficam no SSD já usado pelos experimentos. O sistema tinha apenas 6,4 GB livres no momento da preparação, insuficientes para manter confortavelmente os checkpoints das duas etapas e suas gravações atômicas.

- `curriculum_config.json`, `curriculum_provenance.json` e `queue.json`: configuração e sequência congeladas.
- `pipeline_status.json` e `logs/`: progresso da sequência.
- `synthetic/`: fontes congeladas, manifesto, hashes das entradas, histórico, TensorBoard e checkpoints do pré-treino.
- `handoff.json`: época e SHA-256 do checkpoint selecionado, hash do resumo e registro de que o otimizador não foi transferido.
- `oof/`: fontes, manifesto, histórico, TensorBoard e checkpoints do ajuste real; `oof/test/` contém métricas, máscaras, probabilidades e auditoria final.
- `summary.json`: consolidação das duas etapas após conclusão.

Campanhas existentes permanecem preservadas. O novo experimento usa a mesma organização OOF global da campanha HRNet e não altera a definição dos folds dos produtores.

## Verificação e situação em 03/11/2026

137 testes passaram na suíte completa. A revisão independente identificou dois problemas de integridade, corrigidos com testes de regressão: aceitação de folds de validação/teste trocados e ausência de revalidação da etapa OOF na retomada de uma campanha concluída. Os defaults das opções sintéticas também foram alinhados entre a validação e o dataset.

O smoke GPU concluiu uma época de cada etapa, com crop 256 e batch 3, e avaliou os três patches reservados do smoke. A auditoria final foi válida, nenhuma avaliação de teste ocorreu na etapa sintética e o hash de inicialização do ajuste OOF correspondeu ao melhor checkpoint sintético. Nesse conjunto mínimo, o checkpoint selecionado em ambas as etapas foi a época zero; isso verifica a preservação da baseline e não indica desempenho do treinamento completo. O snapshot GPU precedeu as correções de integridade/validação de configuração; essas correções foram verificadas pela suíte CPU final e não alteram o cálculo dos batches com os valores explícitos usados no smoke.

Evidência: [reports/segrefiner_synthetic_oof_preflight_20261103.json](../../reports/segrefiner_synthetic_oof_preflight_20261103.json).

A campanha completa foi iniciada em 03/11/2026, após a conclusão dessas verificações, em [runs/segrefiner_synthetic_oof_20261103](../../runs/segrefiner_synthetic_oof_20261103). Concluiu em 04/11/2026 às 05h47 BRT, após 13h20, com auditoria válida dos 496 patches de teste.

O [relatório final](../../reports/segrefiner_synthetic_oof_results_20261104.md) registra ganho de IoU de apenas 0,022 p.p. sobre a HRNet coarse e queda de AP50 de 2,686 p.p. O melhor checkpoint veio da época 1 sintética; o ajuste OOF terminou na época 17, sem superar sua época zero. Foram alterados 0,1185% dos pixels válidos. O diagnóstico de scores cruzados aponta a confiança como principal fator da queda de AP: máscara refinada com scores HRNet obtém 37,276%, contra 34,350% com os scores próprios. O AP oficial permanece 34,350%.

TensorBoard: http://localhost:6007, grupos `segrefiner_synthetic_pretrain_20261103` e `segrefiner_oof_after_synthetic_20261103`. A sequência é acompanhada em `pipeline_status.json`, o treinador em `synthetic/progress.json` ou `oof/progress.json`, e a saída em `execution.log` e `logs/`.
