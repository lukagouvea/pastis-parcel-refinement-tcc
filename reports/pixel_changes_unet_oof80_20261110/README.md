# Quantos pixels os refinadores realmente alteraram?

Recontagem independente de todos os496patches do fold5, a partir das máscaras binárias originais e refinadas. Foram7.300.541pixels válidos; void19 é excluído, margem2 é fundo. As contagens TP/FP/FN e de pixels alterados coincidiram exatamente com os exports dos experimentos.

| Modelo | Alterados | % válidos | Média por patch | Mediana por patch | Corrigidos | Novos erros | Saldo de erros removidos |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cascade · sintético | 39.813 | 0.545% | 80.3 | 64 | 20.972 | 18.841 | 2.131 |
| Cascade · ajuste 80/20 | 304.269 | 4.168% | 613.4 | 514 | 172.446 | 131.823 | 40.623 |
| SegRefiner · sintético | 13.865 | 0.190% | 28.0 | 23 | 7.822 | 6.043 | 1.779 |
| SegRefiner · ajuste 80/20 | 13.865 | 0.190% | 28.0 | 23 | 7.822 | 6.043 | 1.779 |

## O que significa para o aprendizado

O SegRefiner selecionado realmente modifica muito pouco:0,190%dos pixels válidos, média28e mediana23por patch. Dos1.004.999pixels originalmente errados na coarse, corrige7.822(0,778%)e deixa997.177erros originais intocados(99,222%), além de introduzir6.043erros novos. Somente3patches não têm nenhuma alteração, mas a alteração nos demais é mínima.

O Cascade depois do ajuste é mais ativo:4,168%dos pixels, média613e mediana514por patch, com alterações em todos os496patches. Antes, alterava0,545%, cerca de80por patch; portanto o ajuste aumentou as alterações em7,64vezes. Corrige17,159%dos erros originais, mas43,324%de suas alterações criam erros novos. O saldo40.623equivale a reduzir4,042%do número original de erros de pixel.

A redução líquida de erros não é a variação de IoU nem de AP: essas métricas têm outros denominadores e, no AP, dependem também da composição dos objetos e da confiança.

O melhor SegRefiner foi a época0 do ajuste. Sua máscara final é exatamente igual à produzida pelo pré-treino sintético em todos os496patches:zero pixels válidos diferentes entre esses dois resultados. No Cascade, as máscaras selecionadas após ajuste diferem do pré-treino em296.466pixels válidos.

O treinamento do SegRefiner não foi uma operação nula: os pesos da última época6 diferem do warm start e todos os1.409valores dos parâmetros do head de saída mudaram. A loss online caiu de0,116714na primeira época para0,100975na sexta; porém nenhuma época superou a validação inicial. As seis métricas de validação ficaram abaixo da época0. Isso sustenta ausência de ganho de validação e pouca correção real no checkpoint selecionado; não prova ausência de atualização ou de aprendizado durante a otimização. As losses online usam corrupções/augmentations regeneradas e não são uma comparação controlada de exemplos fixos.

No Cascade, os33parâmetros do último head mudaram no checkpoint selecionado. O ganho de validação apareceu na época2, e a validação voltou a piorar com mais épocas.

## Verificação da inferência

O código SegRefiner não impõe um teto ao número de pixels que podem ser alterados: o último passo usa sigmoid dos logits e binarização0,5. Há recorte pela bounding box da coarse com padding20 e um bypass somente para coarse vazia. Nenhuma das496coarses de teste é vazia. Foram5.175falsos negativos da coarse fora do recorte (1,248%dos414.646falsos negativos originais); o recorte, sozinho, não explica os99,222%de erros originais intocados. Isso não descarta outros fatores de arquitetura, objetivo de treino ou transferência de distribuição.

## Proveniência e arquivos

O dataset OOF existente tem a dependência indireta do fold5 já registrada no experimento, conforme a escolha do usuário. Estes números descrevem esse mesmo protocolo.

`summary.json`: totais, quantis por patch e trajetórias de validação. `*_per_patch.csv`: todos os496patches por endpoint. `input_provenance.json`: hashes conferidos das máscaras/targets. `weight_changes.json`: comparação numérica dos estados/heads, carregados em CPU. A contagem de valores flutuantes alterados nos estados não é uma medida de qualidade de aprendizado. `analyze.py`: reproduz a recontagem de pixels. `alteracoes_pixels.png/pdf`: gráfico comparativo.
