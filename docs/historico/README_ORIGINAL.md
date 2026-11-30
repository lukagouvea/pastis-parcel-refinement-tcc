# PASTIS — segmentação e refinamento de parcelas agrícolas

## Objetivo e escopo

Este segundo conjunto de experimentos usa o PASTIS para segmentar **background vs. parcela agrícola**, reunindo todos os tipos de crop na mesma classe. O objetivo final é binário: background = `0` e parcela = `1`.

O protocolo reúne as orientações da conversa com o Prof. Hugo em 29/10/2026 e a definição de gerar máscaras coarse OOF e, depois, fazer fine-tuning de refinadores. A [campanha HRNet com o primeiro timestamp](TRAINING_HRNET.md) documenta a configuração, métricas, logs TensorBoard e exportação OOF.

O [primeiro SegRefiner binário sobre HRNet OOF](SEGREFINER_HRNET.md), com RGB do primeiro timestamp, divisão geográfica única e sem bypass de 512 pixels, foi concluído em 31/10/2026. O teste usou o checkpoint da época 8, após early stopping na época 20.

A [campanha SegRefiner com pré-treino sintético e ajuste OOF](SEGREFINER_SYNTHETIC_OOF.md) acrescenta oito corrupções por patch por época antes do ajuste com as máscaras HRNet OOF reais, mantendo RGB mediano e a divisão geográfica fixa.

A [comparação de scores do SegRefiner com máscara fixa](SEGREFINER_SCORE_COMPARISON.md) usa o checkpoint sintético selecionado para comparar confiança HRNet, confiança SegRefiner e misturas na validação completa, sem novo treinamento.

A [triagem de treinamento sintético do SegRefiner](SEGREFINER_SYNTHETIC_SEARCH.md) compara RGB/dez bandas, três learning rates por otimizador e AdamW/SGD com momentum, com reinicialização independente e seleção por AP50 com confiança HRNet.

A [comparação de coarses sintéticas do CascadePSP](CASCADEPSP_SYNTHETIC_COUNTS.md) reutiliza as corrupções do SegRefiner e compara pools de 1/4/8/16 por patch em RGB/dez bandas, com orçamento igual de apresentações e controles OOF. A fila aguarda a campanha SegRefiner atual liberar a GPU.

O [segundo experimento com mediana temporal](TEMPORAL_MEDIAN_EXPERIMENT.md) foi iniciado em 31/10/2026, com nova HRNet OOF e SegRefiner na sequência, mantendo os hiperparâmetros e protocolos do primeiro experimento. A fila e os artefatos ficam no SSD, com acompanhamento em http://localhost:6007.

A [triagem curta do peso da textura](SEGREFINER_TEXTURE_PILOT.md), iniciada em 01/11/2026, compara pesos 5, 1 e 0 por três épocas, usando validação reduzida por época e confirmação na validação completa. Ela não utiliza o teste nem inicia automaticamente outro treinamento longo.

A [comparação curta BCE versus BCE + Tanimoto](SEGREFINER_TANIMOTO_PILOT.md), solicitada em 01/11/2026, mantém a textura desativada nos dois candidatos e o mesmo protocolo de três épocas, com confirmação na validação completa.

A [triagem de Dice e contornos](SEGREFINER_DELINEATION_LOSSES.md) acrescenta Dice pura, BCE + Dice e três combinações de BCE com distância/contornos. A nova fila aguarda a comparação BCE/Tanimoto e um preflight GPU antes de executar seus cinco candidatos.

A [campanha CascadePSP RGB e dez bandas](CASCADEPSP_LOSS_EXPERIMENT.md), solicitada em01/11/2026, compara oito losses por entrada em triagem curta. Depois seleciona a melhor loss de cada entrada pela validação e executa dois treinamentos completos, reiniciados no pré-treinado, com avaliação final do teste.

## Rótulos e margem artificial

No problema binário, todos os rótulos de crop serão convertidos para `1`, e o background será `0`. A label `void` será excluída dos cálculos de métricas. A identificação dos pixels void deve ser preservada durante a preparação das máscaras para permitir essa exclusão.

Como parcelas vizinhas podem ficar unidas ao reunir os crops em uma única classe, os segmentadores serão treinados com três classes:

- Background.
- Parcela agrícola, independentemente do tipo de crop.
- Margem artificial.

A margem será gerada a partir da máscara de instâncias do PASTIS. Conforme a orientação do professor, serão percorridas janelas de `2 × 2` pixels: quando houver mais de um ID de instância na janela, ela será classificada como margem. Isso contempla tanto a separação entre parcelas quanto a separação entre parcela e background.

Na campanha HRNet, a margem usa ID `2`, passo 1 e união dos quatro pixels válidos de cada janela detectada. IDs em void são desconsiderados na comparação, e os pixels void permanecem ignorados. São percorridas apenas janelas inteiramente contidas na imagem.

## Segmentadores e entrada

Os produtores das máscaras coarse serão **HRNet** e **NeuroFixer**. A referência de NeuroFixer fornecida pelo professor é <https://github.com/serdarch/NeuroFixer>.

A [inspeção da HRNet e adaptação proposta](HRNET.md) registra o código disponível, os formatos conferidos no PASTIS e os pontos que precisam ser implementados ou definidos antes do treinamento.

Cada entrada usará **um único timestamp**, conforme a orientação para reduzir o custo do experimento. Para a HRNet, foi escolhido o **primeiro timestamp**, usando as dez bandas Sentinel-2 disponíveis.

## Etapas previstas

1. Preparar os alvos de background, parcela e margem artificial, preservando a identificação de void.
2. Treinar HRNet e NeuroFixer e gerar as respectivas segmentações **OOF (out-of-fold)**. Cada máscara OOF deve ser produzida por um modelo cujo treinamento não incluiu a amostra correspondente.
3. Converter as predições em máscaras coarse binárias, colapsando a classe de margem para background.
4. Usar as máscaras coarse para fazer fine-tuning dos modelos refinadores.
5. Avaliar as máscaras coarse e as máscaras refinadas no problema binário, excluindo void das métricas.

A geração coarse terá organização OOF; a HRNet usa os cinco experimentos geográficos oficiais. Para o **fine-tuning dos refinadores**, será usada uma divisão em **treino, validação e teste, sem validação cruzada**. No SegRefiner, foram confirmados folds 1–3 para treino, 4 para validação e 5 para teste. Esta campanha mantém a organização OOF global solicitada, semelhante ao experimento anterior.

## Avaliação binária

| Classe usada na segmentação | Classe na avaliação |
| --- | --- |
| Background | `0` — background |
| Parcela / qualquer crop | `1` — parcela |
| Margem artificial | `0` — background |
| Void no alvo original | Excluído das métricas |

A margem será colapsada para background nas predições e nos alvos de três classes usados para avaliação. A exclusão de void será feita pela máscara de validade derivada do alvo original e deverá ser respeitada na avaliação tanto das coarses quanto dos resultados refinados.

## Organização das pastas

```text
pastis-parcel-refinement/
├── README.md
├── configs/                 # Configurações a definir
├── splits/                  # Folds OOF e divisão treino/validação/teste
├── scripts/                 # Futuros scripts de preparação, treino e avaliação
├── masks/
│   ├── targets/             # Alvos preparados e identificação de void
│   └── coarse_oof/
│       ├── hrnet/           # Máscaras coarse OOF da HRNet
│       └── neurofixer/      # Máscaras coarse OOF da NeuroFixer
├── checkpoints/
│   ├── coarse/             # Pesos dos segmentadores
│   └── refiners/           # Pesos dos refinadores após fine-tuning
├── logs/                   # Registros das execuções
└── reports/                # Métricas e análises do experimento
```

Os artefatos da campanha HRNet ficam em `runs/hrnet_first_timestamp_oof_20261029/`, conforme [TRAINING_HRNET.md](TRAINING_HRNET.md). As pastas gerais acima continuam disponíveis para a organização das próximas etapas.

## Decisões ainda em aberto

- Configuração específica da NeuroFixer.
- Configurações de outros refinadores além do SegRefiner.
- Hiperparâmetros e critérios de seleção das campanhas futuras.

As métricas solicitadas são IoU, GTC, Recall, Precision, AP e AR. Na HRNet, AP/AR usam o limiar IoU > 0,5 da avaliação histórica, registrados como AP50/AR50.

Essas decisões não são herdadas automaticamente do experimento anterior. Este documento registra somente o escopo definido até aqui.
