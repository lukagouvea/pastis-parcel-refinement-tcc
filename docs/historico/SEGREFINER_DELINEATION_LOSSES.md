# SegRefiner — triagem de Dice e contornos

Solicitada em 01/11/2026, com autorização para deixar de fora formulações incompatíveis com o problema. As variantes abaixo operam sobre a saída binária existente do SegRefiner, sem alterar a arquitetura. Os termos de borda são combinados com BCE para manter supervisão regional em patches sem contorno conhecido; não será testada Boundary Loss isolada.

## Candidatos

| Pasta | Objetivo de otimização |
| --- | --- |
| `dice` | Soft Dice, média de crop e background |
| `bce_dice` | BCE + Soft Dice |
| `bce_boundary` | BCE + Boundary Loss por distância assinada normalizada |
| `bce_boundary_dice` | BCE + Dice das bordas internas |
| `bce_edge` | BCE + L1 balanceada dos pixels de borda interna |

Cada termo ativo tem peso inicial 1. Textura e Tanimoto têm peso 0 em todos. CE é implementada como BCE sobre o logit binário, como no controle anterior. São escolhas iniciais de ablação, não pesos otimizados. A comparação com BCE e BCE + Tanimoto usará os resultados da fila anterior no mesmo protocolo.

## Definições exatas

Todas as operações de loss usam float32. `p = sigmoid(logit)`, `y` é o alvo binário, `V` é a validade e `eps = 1e-6`. Médias de overlap são calculadas por amostra e depois entre amostras com suporte válido; uma amostra/batch sem suporte retorna zero diferenciável.

**Dice regional:** `D(p,y) = (2 sum(p*y) + eps)/(sum(p) + sum(y) + eps)`, com somas somente em `V`. A loss é `1 - [D(p,y) + D(1-p,1-y)]/2`, para supervisionar crop e background inclusive quando um deles está ausente. Não usa denominador quadrático. A máscara `V` é aplicada novamente depois de construir os complementos.

**Contorno interno:** `E(p) = p - min_pool_3x3(p)`. A janela não usa background fictício fora da imagem. Excluir do suporte qualquer centro cuja janela 3×3 contenha void. O mesmo operador extrai `E(y)`; valores/predições em void não geram gradiente nem sementes de borda.

**Boundary Dice:** `1 - D(E(p), E(y))` sobre esse suporte. Sem bordas em alvo/predição, retorna zero; falsas bordas são penalizadas quando presentes. Este termo deve ser distinguido da Boundary IoU usada como métrica de seleção.

**Edge Loss:** L1 entre `E(p)` e `E(y)`, com média separada dos pixels de borda e não borda; depois calcular a média dos grupos presentes. Isso reduz a dominância dos pixels que não são bordas. É uma definição explícita desta ablação, sem novo classificador de bordas e sem reproduzir a loss Sobel suavizada da campanha original.

**Boundary por distância:** construir a distância euclidiana até o contorno interno conhecido de `y`, negativa dentro de crop e positiva fora. Dividir pela diagonal do recorte, `sqrt(H²+W²)`. A loss é a média de `p × distância_assinada` no suporte válido. Calcular as distâncias separadamente por componente conexo válido de quatro vizinhos; não usar void como borda nem como conexão entre componentes. Componentes sem contorno conhecido recebem termo zero, e a BCE continua supervisionando essas regiões. Excluir também a vizinhança 3×3 do void das médias.

Essa Boundary Loss adapta a integral regional proposta por [Kervadec et al., MIDL 2019](https://proceedings.mlr.press/v102/kervadec19a.html). As escolhas de máscara, contorno interno, normalização e componentes válidos são específicas deste experimento. Ela pode ter valor negativo para boas predições, pois a distância dentro do objeto é negativa; isso não indica falha. O [repositório oficial](https://github.com/LIVIAETS/boundary-loss) também explica essa propriedade.

## Protocolo e fila

Mantêm-se mediana temporal RGB, coarses HRNet OOF medianas, checkpoint inicial, seed 42, AdamW, learning rates, batch 3, augmentation e encoder congelado. Cada candidato tem três épocas nos 1.455 patches de treino, os mesmos 64 patches fixos para seleção por `0,5 × (IoU + Boundary IoU)` e uma confirmação em todos os 482 patches de validação.

Void é excluído de loss e métricas. Crop = 1; margem e background = 0. Coarses vazias permanecem na avaliação; não há bypass de 512 pixels. Não acessar arrays do teste nem iniciar automaticamente treinos longos.

1. Aguardar a conclusão bem-sucedida e o relatório consolidado da fila BCE/Tanimoto já em execução, sem alterar seus snapshots.
2. Executar preflight GPU dos cinco candidatos: uma época em três patches de treino e um de validação, em pasta separada.
3. Confirmar finitude e pesos da loss, logging nos três streams TensorBoard, painéis de predição e exportação nativa. Qualquer falha bloqueia a produção e fica registrada.
4. Executar os cinco candidatos sequencialmente. Checkpoints e estados permitem retomar sem repetir candidatos concluídos.

A estimativa inicial para o preflight e os cinco candidatos é **100–125 minutos após a fila anterior terminar**, baseada nos cerca de 20 minutos medidos por candidato. A distância acrescenta trabalho em CPU; a estimativa poderá ser atualizada pelo tempo real. Esta triagem com uma seed e três épocas não confirma o resultado de um treinamento longo.

## Acompanhamento

- [Configuração](../../configs/segrefiner_delineation_pilot.json).
- [Dependências e espera](../../runs/segrefiner_delineation_pilot_20261101/dependency_status.json).
- [Fila dos cinco candidatos](../../runs/segrefiner_delineation_pilot_20261101/pipeline_status.json).
- [Log do processo](../../runs/segrefiner_delineation_pilot_20261101/pilot.log).
- [Resumo parcial/final](../../runs/segrefiner_delineation_pilot_20261101/README.md), após a primeira confirmação completa.
- TensorBoard: http://localhost:6007, prefixo `delineation_pilot`.

Arquivos no SSD: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_delineation_pilot_20261101`. O preflight fica em `delineation_pilot_preflight_20261101`, separado dos resultados de produção. Fontes, configurações, manifestos e proveniência das dependências ficam congelados.

Logs incluem loss total, BCE e cada componente ativa, métricas IoU/GTC/Recall/Precision/Boundary IoU/AP50/AR50, AP/AR small e medium, imagens e o diagnóstico de confiança. Cada candidato exporta máscaras e probabilidades da validação completa. Losses de famílias diferentes têm escalas distintas; a comparação é pelas métricas de validação.

## Verificação da implementação

Passaram 64 testes em CPU, com checks numéricos de Dice e distância assinada, direção dos gradientes, zero gradiente em void, ausência de bordas no padding, casos sem crop e allvoid, coeficientes e bloqueio de dependências. A revisão independente identificou um caminho de execução direta que contornava a espera; ele foi corrigido e o teste de regressão passou. Não restaram defeitos concretos importantes na revisão.

O preflight GPU está programado como pré-requisito automático; não foi executado em paralelo com o treino anterior. O certificado só será gravado depois de verificar as cinco variantes. Tanto a fila completa quanto a execução direta de um candidato exigem a conclusão dos pré-requisitos.

Para retomar a fila:

```bash
docker exec -d pastis-median-campaign /bin/bash -lc 'exec env TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=4 /opt/venv/bin/python -u /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_delineation_pilot_20261101/code/scripts/run_segrefiner_texture_pilot.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_delineation_pilot_20261101 >> /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_delineation_pilot_20261101/pilot.log 2>&1'
```
