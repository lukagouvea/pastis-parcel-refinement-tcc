# SegRefiner: triagem de treinamento sintético

Campanha solicitada em 04/11/2026 para investigar entradas RGB/dez bandas, learning rate e otimizador, mantendo o pré-treino sintético que produziu o melhor checkpoint anterior.

## Configurações

| Entrada | Otimizador | Learning rates principais |
| --- | --- | --- |
| RGB mediano | AdamW | 1e-5, 3e-6, 3e-5 |
| Dez bandas medianas | AdamW | 1e-5, 3e-6, 3e-5 |
| RGB mediano | SGD momentum 0,9 + Nesterov | 1e-3, 3e-3, 1e-2 |
| Dez bandas medianas | SGD momentum 0,9 + Nesterov | 1e-3, 3e-3, 1e-2 |

São 12 candidatos, três épocas por candidato, com RGB/dez bandas intercalados para cada combinação de otimizador/LR. Todos reiniciam independentemente nos pesos LR originais. O checkpoint sintético anterior serve como referência experimental, sem inicializar os novos candidatos.

As faixas de LR são específicas de cada otimizador. As implementações usadas são as nativas [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW) e [SGD](https://docs.pytorch.org/docs/main/generated/torch.optim.sgd.SGD_class.html) do PyTorch. Weight decay zero nos dois; os grupos encoder usam LR 0,1 × LR principal, permanecendo congelados nesta triagem. AdamW é o otimizador histórico. Não se adiciona Adam como outra variante de AdamW com weight decay zero, pois isso não oferece a distinção pretendida.

## Protocolo comum

- Treino nos folds 1–3, 1.455 patches. Oito corrupções por patch por época: 11.640 amostras/época, 34.920 exposições por candidato. Corrupções e 10% de identidade iguais ao primeiro pré-treino sintético; seed 42, mesmas ordens de patches e augmentations para todos os candidatos.
- BCE sem textura, crop 256, padding 20, batch 3, AMP, clipping 1.0, zero workers. Encoder congelado durante as três épocas. Na variante de dez bandas, as conexões RGB/máscara permanecem preservadas e as sete novas bandas, iniciadas em zero, treinam desde o começo.
- Validação OOF real: subconjunto fixo de 64 patches do fold 4 por época, escolhido apenas por estratos de área coarse. O melhor checkpoint, incluindo época zero, é confirmado nos 482 patches de validação completa.
- Critério primário: AP50 da máscara refinada com os scores HRNet, conforme a comparação anterior. Melhora mínima de 1e-4 na escala 0–1. Scheduler ReduceLROnPlateau comum, fator 0,5, paciência 2, mínimo 1e-7.
- Reportar AP/AR com scores HRNet e próprios, IoU, Boundary IoU, GTC, Recall, Precision e faixas all/small/medium. A mistura de probabilidades não muda a máscara: o score HRNet é a média sobre os pixels válidos de cada componente refinado.
- Não treinar com coarses OOF nesta fila nem avaliar novamente o fold 5. Trata-se de triagem sintética com validação real, não da segunda etapa do currículo anterior.

A seleção atual por AP50 e o proxy de 64 patches diferem da seleção por IoU/Boundary IoU na validação completa do primeiro pré-treino. Portanto, a configuração RGB/AdamW/1e-5 reproduz o treinamento base, mas pode selecionar outra época. A confirmação completa reduz a dependência do proxy, sem avaliar todas as épocas na validação completa.

## Execução e integridade

Configuração: [configs/segrefiner_synthetic_search.json](../../configs/segrefiner_synthetic_search.json). Treino: `parcel_segrefiner/synthetic_search.py`. CLI: `scripts/run_segrefiner_synthetic_search.py`.

Artefatos no SSD, com link local `runs/segrefiner_synthetic_search_20261104`. Fontes, configurações, splits, fila e hashes das entradas são congelados antes da execução. A fila inicia com preflight GPU e executa os candidatos sequencialmente, com travas de execução. O último checkpoint mantém modelo, melhor modelo, otimizador, scheduler, scaler e RNG; uma época interrompida é repetida a partir do fim da anterior.

O preflight usa três patches de treino distintos, não três réplicas de um só patch. Exige equivalência numérica inicial RGB/dez bandas nos seis timesteps e na inferência nativa; em seguida testa um batch real em todas as 12 configurações. Loss e updates precisam ser finitos, todas as sete bandas adicionais precisam atualizar e os buffers RGB/máscara precisam permanecer iguais.

As saídas de validação completa recebem hashes vinculados ao checkpoint. `completion.json` sela o resumo e a configuração; retomadas e consolidação conferem também a correspondência das métricas do ranking com o arquivo auditado. Uma interrupção antes do selo de conclusão permite recalcular a validação a partir do último checkpoint.

```bash
/opt/venv/bin/python -u /workspace/pastis-parcel-refinement/scripts/run_segrefiner_synthetic_search.py prepare \
  --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_synthetic_search_20261104 \
  --config /workspace/pastis-parcel-refinement/configs/segrefiner_synthetic_search.json

/opt/venv/bin/python -u /workspace/pastis-parcel-refinement/scripts/run_segrefiner_synthetic_search.py run \
  --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_synthetic_search_20261104
```

O mesmo comando `run` retoma a fila. Os modos `preflight`, `trial --candidate NOME` e `verify` usam o runner congelado. O último também verifica as saídas dos candidatos concluídos. O resumo parcial é atualizado após cada candidato.

Acompanhamento: `pipeline_status.json`, `logs/`, `execution.log`, `summary.json` e `README.md` na campanha. Cada candidato tem histórico, progresso, checkpoints, máscaras/probabilidades nativas e métricas. TensorBoard em http://localhost:6007, grupo `segrefiner_synthetic_search_20261104`.

Estimativa inicial: 12–16 horas para os 12 candidatos, baseada no treino sintético anterior (~18–20 minutos de otimização por época), com proxy por época e uma confirmação completa por candidato. É uma estimativa; a fila registra os tempos reais. A pergunta de orçamento foi opcional e a grade padrão segue o treinamento autorizado.

## Verificação

Os testes cobrem os grupos/updates de AdamW e SGD em RGB/dez bandas, serialização de estado, retomada bit a bit de uma época interrompida, exclusão do fold 5, seleção por AP50 HRNet, cobertura dos patches no preflight e adulteração de saídas/resumos. A revisão independente encontrou dois problemas antes da execução: cobertura incorreta do batch de preflight e resumo de ranking não vinculado à auditoria. Ambos foram corrigidos com regressões RED→GREEN.

A suíte completa usa o SSD para fixtures de arquivos e um caminho nativo curto específico para sockets de multiprocessing, evitando os limites de espaço, caminhos Unix e aliases identificados na campanha anterior. **153 testes passaram** após as correções da revisão.

O preflight GPU passou nas 12 configurações, com crop 256 e batch 3. A equivalência inicial RGB/dez bandas foi confirmada nos seis timesteps e na saída nativa; todas as sete bandas adicionais receberam updates finitos, mantendo os buffers RGB/máscara. Pico máximo alocado medido: **5,186 GiB**. O preflight é verificação funcional de um batch por candidato, não estimativa de qualidade após treinamento.

Certificado e evidências: [reports/segrefiner_synthetic_search_preflight_20261104.json](../../reports/segrefiner_synthetic_search_preflight_20261104.json). A fila completa concluiu os 12 candidatos em 05/11/2026 às 01h11 BRT, após 13h47. O melhor AP50 híbrido foi 34,784%, com dez bandas/AdamW/LR 3e-6, checkpoint da época 1 após três épocas treinadas. HRNet coarse: AP50 34,373%; IoU 71,393%, contra 71,408% do melhor SegRefiner. O avanço sobre a referência sintética RGB anterior com score HRNet foi de apenas 0,040 p.p. de AP50.

O [relatório conjunto final](../../reports/synthetic_refiners_final_20261105.md) contém os rankings dos 12 candidatos e a comparação com CascadePSP. Não se observou vantagem consistente de dez bandas em todas as combinações. Scores próprios continuam abaixo do AP da HRNet. São resultados de validação, sem novo teste.

As comparações são exploratórias de validação: o teste anterior motivou esta investigação, e a seleção reutiliza fold 4. Confirmação de generalização exige outra divisão geográfica. Nenhum resultado futuro desta campanha deve ser apresentado como estimativa de teste independente.
