# SegRefiner: geração sintética v2 sem produtores

Implementada em 06–07/11/2026 por solicitação do usuário. A nova variante controla a distribuição de dificuldade, amplia erros sobre regiões e combina operações. Treino, scheduler, parada e seleção continuam sem previsões ou estatísticas de produtores. Nenhum treino novo foi iniciado e nenhuma campanha existente foi alterada.

O diagnóstico histórico com HRNet motivou a revisão; os parâmetros da v2 são priors geométricos explícitos, sem ajuste às suas previsões. Isso não é uma alegação de independência de todo o histórico da pesquisa nem evidência de melhora do refinador em teste.

## Gerador

Código separado em `parcel_segrefiner/synthetic_v2.py`. A ausência de `synthetic_generator` no controlador mantém o gerador legado; a nova configuração usa `model_agnostic_v2` e sela a política completa junto com as fontes da futura campanha.

Cada patch recebe duas réplicas médias, uma forte e uma leve. Uma vez a cada cinco épocas, com fase por patch, a leve vira identidade. A ordem das quatro réplicas é permutada deterministicamente; os parâmetros mudam com seed, época, patch e réplica.

| Dificuldade | Proporção em cinco épocas | IoU solicitada com GT |
|---|---:|---:|
| Identidade | 5% | 1 |
| Leve | 20% | [0,85; 0,95] |
| Média | 50% | [0,65; 0,85) |
| Forte | 25% | [0,35; 0,65) |

As faixas são escolhas iniciais de projeto, não valores calibrados em HRNet. O gerador procura um candidato por no máximo16 tentativas. Se não atingir a faixa, devolve o candidato mais próximo com `in_band=false`, `fallback=closest_candidate`, IoU real, receita solicitada/usada e número de tentativas. A distribuição realizada pode diferir da solicitada; nenhum fallback é apresentado como sucesso.

GT vazio usa faixas de falsos positivos sobre os pixels válidos: leve1–5%, média5–15%, forte15–30%. Sem pixels válidos, a saída é vazia e o motivo fica explícito. Entradas inválidas são rejeitadas.

Operações: deformação local de borda, deslocamento, buracos, blobs, reamostragem, remoção e inclusão de regiões, cortes e pontes entre regiões. Escalas derivam da geometria do GT e das áreas dos componentes. Os componentes conexos são aproximações de regiões binárias; não correspondem necessariamente aos IDs originais das parcelas. Uma operação pode não ter efeito quando a geometria não a permite, por exemplo fundir um único componente.

Treino usa receitas de uma ou duas operações; pode trocar a receita durante a busca limitada para não ficar preso a uma região de área discreta incompatível com a faixa. A receita efetivamente usada fica registrada. As máscaras são geradas online; não se grava um novo banco de máscaras por época.

IoU e aceitação são calculadas na resolução nativa, nos pixels válidos. O recorte256, padding20, interpolações, augmentations de rotação/flip e `q_sample` permanecem. Portanto a faixa nativa não é uma garantia da dificuldade exata da entrada final da rede. A política atual controla dificuldade por IoU; erro de borda e FP/FN continuam nas métricas de validação, mas não são alvos simultâneos de aceitação.

## Validação e protocolo

- Treino: somente folds1–3, imagens e GT; o adaptador rejeita `load_coarse=True`.
- Seleção: fold4, banco principal fixo, uma máscara por patch, seed1729. Mesmas famílias/receitas de treino, sem previsões reais.
- Estresse: fold4, banco fixo separado, seed1733, quatro receitas de três operações que não entram no treino. É um teste de composições nominais reservadas, não um novo dataset independente; operações podem ser inefetivas em geometrias degeneradas.
- O estresse é avaliado após carregar os melhores pesos selecionados no banco principal. Não entra em scheduler, early stopping ou escolha do checkpoint.
- Os dois bancos e a política recebem hashes. O código verifica integridade, domínio, IDs, folds e ausência de máscaras em void.
- O fold5 e os produtores reais permanecem nas etapas posteriores de avaliação existentes. Não foram acessados pelo gerador nem pela auditoria v2.

A configuração `configs/segrefiner_agnostic_v2.json` usa o controlador agnóstico existente. Esse controlador continua com a comparação histórica entre early stopping de até30 épocas e60 épocas fixas; o arquivo de configuração **não inicia nem agenda** esses treinos. O limite/delineamento de uma futura campanha deve ser decidido antes de executar `run`.

## Auditoria realizada

Artefatos em `reports/segrefiner_synthetic_v2_audit_20261107/`. Foram lidos somente os1.455 GTs de treino, sem imagens, previsões ou arrays de teste. Época1, seed42, quatro réplicas:5.820 máscaras. Metadados do manifest definem o split; apenas entradas `train` são abertas.

| Dificuldade solicitada | Máscaras | Dentro da faixa | IoU média |
|---|---:|---:|---:|
| Identidade | 289 | 289 | 1,000 |
| Leve | 1.166 | 1.118 | 0,907 |
| Média | 2.910 | 2.865 | 0,749 |
| Forte | 1.455 | 1.339 | 0,555 |

No total,5.611/5.820(96,41%) atingiram a faixa. Há209 fallbacks(3,59%). IoU média0,745; mediana0,751;5,57% com IoU>=0,95. Alteração média:11,38% dos pixels válidos. Média de4,94 tentativas.

A auditoria anterior do legado reconstruiu três épocas, também nos1.455 patches, e encontrou32,33% com IoU>=0,95. Esta comparação descreve a concentração de máscaras quase perfeitas; não é um teste pareado de ganho de generalização. A IoU média v2 é maior que a da mistura antiga: a mudança redistribui a dificuldade e os tipos de erro, não aumenta uniformemente a degradação.

Para reproduzir em **um diretório novo**, sem treinamento:

```bash
python3 scripts/audit_synthetic_v2.py \
  --manifest /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_agnostic_es_vs60_20261105/split_manifest.json \
  --targets /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/hrnet_median_oof_20261031/inputs/targets \
  --output reports/segrefiner_synthetic_v2_audit_new \
  --epochs 1
```

O caminho de cache contém `hrnet`, mas somente `inputs/targets/*.npy` é lido. A ferramenta não carrega `coarse/`, probabilidades ou imagens. O CSV contém um registro por máscara; o JSON contém hashes dos alvos e do código, contagens, faixas, receitas e fallbacks. Os exemplos incluem todos os quatro sorteios da época1 em patches escolhidos por quantis de área; asterisco marca fallback.

## Verificação

193 testes CPU passaram, incluindo seis do gerador, quatro de integração e um da ferramenta de auditoria, além da regressão existente. Os testes de integração usam uma rede pequena real para verificar que a retomada produz pesos e sequência de scores idênticos. O diretório de coarses é removido dos fixtures, demonstrando que treino e validação não dependem dele. Uma revisão independente não encontrou problemas importantes ou críticos.

O `/tmp` do contêiner tinha menos espaço que a reserva dos testes de staging. A execução final colocou fixtures no SSD e manteve sockets IPC em `/tmp`; nenhuma asserção de teste ou implementação de staging foi alterada. Os detalhes e hashes estão em `reports/segrefiner_synthetic_v2_audit_20261107/verification.json`.

Nenhum preflight com o modelo completo em GPU e nenhum treino de produção foram executados. O próximo experimento deverá usar uma nova pasta, congelar fontes/política/bancos e passar pelo preflight v2 já integrado antes de treinar. O gerador legado, seus resultados e os snapshots históricos permanecem preservados.
