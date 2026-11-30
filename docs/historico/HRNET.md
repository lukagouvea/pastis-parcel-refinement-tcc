# HRNet — inspeção e adaptação proposta

Inspeção realizada em 29/10/2026. Este documento descreve o código e os dados disponíveis e propõe a adaptação ao protocolo do [experimento](README_ORIGINAL.md). Não implementa nem inicia treinamentos.

Atualização: a adaptação foi implementada e a campanha com o primeiro timestamp foi iniciada posteriormente. Consulte [TRAINING_HRNET.md](TRAINING_HRNET.md) para as decisões adotadas, caminhos reais e acompanhamento. As opções em aberto abaixo descrevem o estado da inspeção inicial.

## Código disponível

A pasta `../HRNet/` contém apenas `hrnet.py`, com a classe `HighResolutionNet`. Não contém leitor de dados, rotina de treinamento, configurações de campanha ou exportação OOF.

A implementação tem largura base de 48 canais e módulos OCR. Seu construtor recebe `in_channels`, `n_classes` e `timestamps` (`hrnet.py:485`). Portanto, já permite um timestamp e três classes sem alterar as cabeças da arquitetura.

A entrada é um tensor `[B, C, H, W]`: o `forward` não recebe uma dimensão temporal separada. Para um único timestamp, o leitor deve selecionar uma aquisição da série e entregar suas bandas como canais.

O retorno padrão é `(out, out_aux)`, com logits principais e auxiliares (`hrnet.py:817–830`). Para patches de 128 × 128, a estrutura preserva essa resolução na saída: as primeiras convoluções têm passo 1 e os ramos são interpolados para a resolução do primeiro ramo. Isso foi conferido no código, sem execução do modelo.

## Dados conferidos

O PASTIS está disponível no host em `/mnt/ssd1tb/pastis/PASTIS`. A configuração existente de desenvolvimento mapeia `/mnt/ssd1tb/pastis` para `/workspace/pastis`.

Foram encontrados:

- 2.468 arquivos `DATA_S2/S2_<patch_id>.npy`.
- 2.433 arquivos `ANNOTATIONS/TARGET_<patch_id>.npy`.
- 2.433 arquivos `INSTANCE_ANNOTATIONS/INSTANCES_<patch_id>.npy`.

Todos os IDs com máscara semântica possuem imagem e máscara de instâncias. A seleção das amostras deve partir dos patches anotados, pois há imagens adicionais sem alvo semântico correspondente.

Nas amostras `10000`, `10001` e `10002`, foram conferidos:

| Informação | Formato observado |
| --- | --- |
| Série Sentinel-2 | `[43, 10, 128, 128]` |
| Arquivo de anotação | `[3, 128, 128]` |
| Máscara semântica | Primeiro plano do arquivo de anotação: `target[0]` |
| IDs de instância | `[128, 128]`, em arquivo separado |

Os rótulos usados pelo código PASTIS existente são background `0`, crops `1` a `18` e void `19`. O loader original também lê a semântica de `TARGET_<id>.npy[0]` e as instâncias de `INSTANCES_<id>.npy`.

## Preparação dos alvos

O processamento definido para o experimento é:

1. Ler a semântica original e preservar `valid_mask = semantic != 19`.
2. Converter os crops `1…18` para parcela `1` e manter background `0`.
3. Detectar as janelas 2 × 2 com mais de um ID na máscara de instâncias original, incluindo o ID de background na comparação.
4. Marcar a margem no alvo de três classes, preservando a identificação dos pixels void.

Como convenção de implementação, proponho usar margem `2` e manter void `19` como valor ignorado, fora das três classes preditas. Esses valores propostos não acrescentam uma quarta saída ao modelo.

O passo das janelas, os pixels marcados em cada janela e a interação com void ainda precisam ser definidos. Uma opção a avaliar é usar passo 1, marcar os quatro pixels válidos das janelas detectadas, combinar sobreposições por união e desconsiderar IDs localizados em void na detecção. Essa opção ainda não foi adotada como regra do experimento.

O uso dos IDs foi verificado nas três amostras: respectivamente, 1.118, 576 e 668 janelas 2 × 2 continham somente pixels de crop válidos, mas mais de um ID de instância. A máscara binária não distinguiria essas fronteiras. Essas contagens são diagnósticas; não representam máscaras finais de margem.

## Entrada, treinamento e inferência propostos

Selecionar uma única aquisição por patch e registrar sua data e índice. A regra de seleção ainda está em aberto; usar a mediana temporal do experimento anterior não corresponde a selecionar um timestamp.

Se forem usadas as dez bandas disponíveis, a construção será `HighResolutionNet(in_channels=10, n_classes=3, timestamps=1)`. A seleção de bandas ainda precisa ser decidida; o parâmetro de canais permite outra seleção.

Para treinamento, proponho entropia cruzada nas saídas principal e auxiliar, com peso auxiliar configurável. Recomendo ignorar void também na loss, preservando sua identificação e tratando batches totalmente void sem gerar valores indefinidos. O tratamento de void na loss e o peso auxiliar ainda não foram definidos pelo protocolo.

Na inferência, usar `out.argmax(dim=1)` da saída principal para obter as três classes e gerar a coarse binária por `prediction == 1`. Background e margem tornam-se `0`. Aplicar a mesma conversão ao alvo com margem e calcular as métricas apenas onde a semântica original não é void.

## Geração OOF e refinamento

Será necessário criar a rotina de treinamento e exportação OOF da HRNet. Cada patch deve receber a predição de um produtor que não o utilizou no treinamento; o conjunto exportado também deve ficar fora da seleção do checkpoint desse produtor.

O código anterior contém um esquema de cinco experimentos geográficos em `../pastis-refinement/src/pastis_refinement/folds.py`. Ele é uma referência disponível, não uma escolha automática para este experimento.

A divisão fixa de treino, validação e teste dos refinadores deve ser compatibilizada com os conjuntos usados pelos produtores coarse. Ser OOF para a própria amostra não basta para garantir essa separação em toda a cadeia: é preciso conferir se os rótulos do teste final participam do treinamento de produtores que geram entradas para o treino do refinador. O protocolo dessa relação ainda está em aberto.

## Cuidados específicos desta implementação

- O modelo usa `SyncBatchNorm`. A compatibilidade com o dispositivo e a forma de paralelização escolhidos deve ser verificada em uma execução curta.
- `init_weights(pretrained=...)` filtra nomes de parâmetros, mas não filtra formatos incompatíveis (`hrnet.py:847–861`). Se forem escolhidos pesos pré-treinados com outra entrada ou outras classes, a carga precisará verificar os formatos.
- O leitor antigo de refinamento exige máscaras coarse já existentes e seu modo binário seleciona uma única classe. Ele não prepara diretamente os alvos crop/background/margem necessários aqui.
- O protocolo antigo inclui avaliações com void como negativo. Essa regra não deve ser reutilizada neste experimento.

## Verificação antes de um treinamento completo

- Conferir alvos visuais em fronteiras parcela/background e parcela/parcela, inclusive entre parcelas do mesmo crop.
- Verificar que a criação da margem preserva a exclusão de void.
- Executar uma passagem de treino e inferência com uma aquisição, conferindo as duas saídas `[B, 3, H, W]` e a loss finita.
- Verificar que alterar predições apenas em pixels void não altera as métricas.
- Conferir os manifests de treino, validação, teste e exportação OOF.

A sintaxe Python da HRNet foi validada com `ast.parse`. A inspeção dos arquivos PASTIS foi executada com NumPy. O interpretador `python3` consultado não tem PyTorch instalado; portanto, execução do modelo, consumo de memória e compatibilidade de GPU ainda não foram validados.
