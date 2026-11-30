# CascadePSP — Generalized Dice e augmentation

Em 02/11/2026 foi solicitada a GDL de Sudre et al. (2017) e augmentation de flip, rotation e brightness/contrast. A Dice previamente testada era macro Dice binária, não Generalized Dice.

## O que foi implementado

GDL binária com probabilidades complementares de background/crop e pesos inversos do quadrado do volume de cada classe, por amostra. Pixels void não entram nos volumes, na loss ou nos gradientes. Cálculo float32; classes ausentes recebem o maior peso finito conforme a implementação NiftyNet; pesos normalizados por seu máximo e epsilon 1e-6. Amostras all-void não supervisionam. A loss é a média das seis saídas do CascadePSP, sem adicionar BCE ao total GDL.

Fontes: [Sudre et al., 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC7610921/) e [NiftyNet, generalised_dice_loss](https://github.com/NifTK/NiftyNet/blob/dev/niftynet/layer/loss_segmentation.py).

Os flips horizontal/vertical (p=0.5 cada) e rotações uniformes 0/90/180/270 graus já existiam. Foi acrescentada fotometria opcional: p=0.5 para aplicar brightness e contrast, fatores independentes uniformes [0.9,1.1], compartilhados entre todas as bandas. Contraste em torno da média espacial por banda; clipping em [0,1]. Transformação depois do P2/P98 e antes da normalização por média/desvio, para que o percentil não cancele o efeito. Só a imagem de treino recebe fotometria; coarse/alvo/valid e validação não recebem esse ajuste.

Os parâmetros fotométricos são determinísticos por seed/época/patch e usam gerador local. O RNG de geometria é preservado. A época é derivada do step restaurado e len(loader), permitindo retomada equivalente. Defaults anteriores continuam sem fotometria.

## Comparação enfileirada

A fila aguarda a campanha AP/AR atual concluir e verifica seus arquivos/proveniência/resultados antes de resolver a loss de controle por entrada. Em seguida, faz pré-teste GPU GDL + augmentation em RGB/dez bandas, com gradientes finitos e aprendizagem nas bandas adicionais.

Por entrada, quatro treinos novos:

| Loss | Geometria existente | Geometria + brightness/contrast |
| --- | --- | --- |
| Loss vencedora AP/AR atual | 3 épocas | 3 épocas |
| GDL | 3 épocas | 3 épocas |

Total: oito treinos, 24 épocas. Mesmos dados medianos HRNet OOF, seed 42, batch 4 e otimizador/LR. Melhor época por média AP50/AR50 em 64 patches fixos, confirmação em 482 e ranking final por entrada. Margem como background e void ignorado. Sem teste ou treinamento completo nesta fila. A comparação separa os efeitos de loss e fotometria; não presume redução de overfit.

## Verificação e acompanhamento

Passaram 113 testes CPU, incluindo fórmula GDL em fixture independente, ausentes/all-void/float16, seis saídas, máscaras intactas, correspondência RGB/dez bandas, RNG e retomada real de treino. Revisão independente sem bloqueios após corrigir a verificação dos arquivos cobertos pelo manifesto da campanha anterior.

Campanha: `runs/cascade_gdl_augmentation_20261102`; estado em `pipeline_status.json` e `dependency_status.json`. Fontes/request congelados em `bootstrap_provenance.json`; baselines/configurações serão resolvidos e vinculados em `resolved_provenance.json` após a campanha anterior terminar.

[TensorBoard](http://localhost:6007), grupo `cascade_gdl_augmentation`. Estimativa inicial: 35–45 minutos de execução depois da fila atual, incluindo confirmação e I/O. Pré-teste GPU ainda é etapa futura da fila, executado antes dos oito candidatos.

## Reinício após falha de sincronização

A tentativa original parou antes de qualquer treino: o resumo da campanha anterior foi reescrito durante sua finalização, alterando o hash. Resultados e vencedores não mudaram. O controlador agora espera o produtor encerrar e vincula o hash aos bytes efetivamente lidos. Passaram 115 testes. A campanha corrigida está em `cascade_gdl_augmentation_20261102_v2`, acessível pelo mesmo atalho do workspace/TensorBoard; a tentativa anterior foi preservada em `runs/cascade_gdl_augmentation_failed_20261102`.

Reiniciada em 02/11 às21h40 BRT. Controle resolvido: BCE+Edge para RGB e dez bandas. O pré-teste GPU GDL passou nos dois inputs, com gradientes finitos; os oito treinos começam agora. Previsão atualizada: 22h20–22h30 BRT.
