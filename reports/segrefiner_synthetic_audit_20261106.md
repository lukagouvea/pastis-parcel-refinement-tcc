Análise das máscaras sintéticas do SegRefiner — 06/11/2026

A suspeita se confirma parcialmente: a mistura contém muitas máscaras quase perfeitas e pouco controle da diversidade dos erros. A intensidade não é uniformemente baixa; várias operações geram erros fortes. Não foi encontrado reaproveitamento das mesmas quatro máscaras ao longo de todas as épocas.

Método da auditoria: reconstrução das épocas 1, 2 e 3, quatro réplicas por patch, nos 1.455 patches dos folds de treino 1–3: 17.460 máscaras. Foram utilizados os alvos reais, a seed 42 e a função corrupt_mask extraída sem alteração da fonte congelada da campanha segrefiner_agnostic_es_vs60_20261105. Essa função coincide, por comparação da AST, com a campanha segrefiner_synthetic_4_full_20261105 e a fonte atual. As diferenças históricas observadas no wrapper adicionam metadados e mantêm a sequência de sorteios. Uma seleção de 72 amostras foi conferida diretamente com synthetic_sample no contêiner original do treino; operações e contagens de pixels alterados coincidiram.

As métricas abaixo usam resolução nativa, somente pixels válidos (encoded != 19), antes do recorte, redimensionamento e mistura q_sample. Não medem a qualidade de saída do refinador. A comparação HRNet usa os mesmos 1.455 patches de treino e o produtor OOF já existente. Não foi usada a avaliação do fold de teste. Todos esses patches possuem GT positivo; portanto não há estatísticas de patches vazios nesta auditoria.

Como funciona:

- Uma máscara parte do GT binário e recebe exatamente uma operação, ou identidade com probabilidade 10%.
- Entre as sete operações, a escolha é uniforme. As quatro réplicas são independentes, sem garantia de quatro tipos diferentes.
- Erosão/dilatação: 1–4 iterações com o elemento estruturante padrão do SciPy. Deslocamento: −4 a +4 pixels por eixo, impedindo vetor zero. Buracos/blobs: 1–4 discos de raio 1–8 pixels. Reamostragem: fatores 2, 4 ou 8. Elástico: campos gaussianos com sigma 4 e desvio padrão sorteado entre 1 e 4 pixels por eixo.
- A seed combina seed global, época, patch e réplica. Os treinadores chamam set_epoch a cada época. As máscaras são geradas online, sem um banco fixo de quatro máscaras de treino.
- Na campanha agnóstica são 5.820 amostras por época. early_stop completou 15 épocas e long_60 completou 60: respectivamente 60 e 240 sorteios por patch ao longo do treino; isso não garante 60/240 máscaras únicas.

| Operação | Amostras | IoU médio com GT | Pixels válidos alterados, média |
|---|---:|---:|---:|
| identity | 1744 | 1.000 | 0.00% |
| erode | 2216 | 0.425 | 21.11% |
| dilate | 2266 | 0.641 | 20.68% |
| shift | 2180 | 0.553 | 21.23% |
| holes | 2381 | 0.971 | 0.86% |
| blobs | 2261 | 0.965 | 0.95% |
| resample | 2209 | 0.589 | 18.99% |
| elastic | 2203 | 0.590 | 18.46% |

No conjunto sintético, 9,99% das máscaras ficaram intactas e 32,33% tiveram IoU >= 0,95. Buracos e blobs têm IoU mediano próximo de 0,98 e alteram menos de 1% dos pixels válidos, em média. Identidade + esses dois tipos representam aproximadamente 36% das escolhas esperadas do gerador.

Por outro lado, erosão apresenta IoU médio 0,425 e alteração média de 21,11% dos pixels válidos. Deslocamento altera 21,23%, e deformação elástica, 18,46%. Aumentar indiscriminadamente todas as intensidades não é sustentado por esses números.

A diversidade geométrica é razoável: média de 3,89 máscaras distintas nas quatro réplicas de um patch por época, mas apenas 3,31 nomes de operação distintos (incluindo identidade). Repetir a operação não implica repetir a máscara, pois os parâmetros também são sorteados. Apenas 0,023% dos grupos de quatro máscaras ficaram inteiramente intactos.

Comparação com HRNet OOF: IoU médio sintético 0,713 versus 0,672 do HRNet; medianas 0,702 e 0,727. Alteração média de pixels válidos: 12,99% e 13,81%, respectivamente. Nenhuma máscara HRNet alcançou IoU >= 0,95 nesses patches, contra 32,33% das sintéticas. As médias próximas escondem distribuições distintas: a mistura sintética concentra muitos exemplos muito fáceis e outros bastante degradados. Isso não demonstra causalmente que a mistura limita a qualidade final do modelo.

Há ainda uma segunda redução do erro na entrada da rede: q_sample escolhe cada pixel entre GT e coarse. A probabilidade de escolher GT é [0,8; 0,64; 0,48; 0,32; 0,16; 0], com timestep uniforme. Para uma máscara já recortada/redimensionada e pixels válidos, permanece em expectativa 60% do desacordo coarse/GT. Essa é parte da formulação atual de difusão; não constitui, isoladamente, um bug e não deve ser removida para compensar o gerador. A fração de erro medida na resolução nativa não deve ser multiplicada diretamente para afirmar a fração exata na rede, pois há recorte e interpolação entre as duas etapas.

Limitações do gerador identificadas no código:

- Só uma operação por máscara: não há combinação explícita de deformação de borda, buracos e falsos positivos na mesma amostra.
- Não existe controle de severidade por IoU ou pela área perturbada, nem repetição de sorteio quando uma alteração é quase imperceptível. Os raios usam pixels absolutos, sem adaptação à área da região.
- Erosão/dilatação/deslocamento atuam globalmente. Buracos/blobs são círculos aleatórios, sem contexto da imagem. Não há operação explícita de remover/adicionar parcelas inteiras, nem programação específica para separação/fusão de regiões. Fusão ou separação podem ocorrer incidentalmente nas operações existentes.
- O banco de validação sintética da campanha agnóstica usa o mesmo gerador, seed fixa e uma máscara por patch. Ele é reprodutível, mas sua seleção pode não revelar tipos de erro ausentes no gerador.
- Os testes existentes verificam reprodutibilidade e alteração em uma figura simples; não estabelecem uma distribuição mínima de dificuldade em máscaras reais.

Recomendação para uma futura variante: controlar a distribuição de dificuldade, reduzir a concentração em exemplos quase perfeitos, tornar buracos/blobs proporcionais à região afetada e incluir combinações de erros e operações sobre regiões completas. Manter alguns exemplos fáceis para preservar máscaras já boas. Aumentar apenas synthetic_repeats amplia a exposição à mesma distribuição; não corrige seu desenho. Qualquer comparação deve manter fontes históricas congeladas e usar treino/validação para definir os parâmetros, sem calibrar no fold de teste. Nenhum gerador ou experimento foi modificado e nenhum treino foi iniciado nesta análise.

Arquivos associados: segrefiner_synthetic_audit_20261106.json (resumos), segrefiner_synthetic_audit_20261106_samples.csv (17.460 registros), segrefiner_synthetic_audit_20261106_examples.png (exemplos determinísticos por área positiva, na época 1).
