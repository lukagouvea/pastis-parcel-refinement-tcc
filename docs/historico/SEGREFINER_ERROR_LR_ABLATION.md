# SegRefiner: peso nos erros originais e aumento de LR

Dois ajustes independentes, em sequência na GPU. Mesmo pré-treino sintético v2 de60épocas, checkpoint18; não continuar do ajuste anterior nem encadear o segundo aos pesos do primeiro.

A: BCE ponderada por erro da coarse original (3 nos erros,1 nos acertos), normalizada pela soma dos pesos válidos, somada à Edge original com coeficiente1; LR1e-6.

B: exatamente a mesma loss e os mesmos parâmetros de A, alterando somente o LR do decoder e filtros espectrais para3e-6. EncoderRGB continua congelado; grupo encoder mantém1e-7 sem atualização. AdamW novo por caso, WD0, batch3, AMP, clip1.

Os erros são identificados entre a coarse recebida do dataset após crop/resize e o GT correspondente, antes de q_sample. A mistura de denoising permanece igual e nunca determina os pesos. Pixels void têm peso0 e não geram gradiente. Nenhum GT é usado na inferência nativa de seis passos.

Protocolo mantido:10bandas, fold1–3treino/4val/5teste, cinco apresentações por patch (quatro reais com sorteioHRNet/U-Net2D50/50 e uma sintética forte), até30épocas/paciência6, seleção médiaIoU/BoundaryIoU dos dois produtores e época0 elegível. Apenas este split; sem validação cruzada. OOF existente reutilizado com as dependências indiretas conhecidas.

Fila: A preflight/treino/testeHRNet/testeUNet/report → B mesma sequência → comparação com a baseline BCE+Edge não ponderada deLR1e-6. Exportar métricas antes/depois, confiança própria e auxiliar do produtor, contagens de alterações úteis/prejudiciais. Snapshots preservam modelo/otimizador/scheduler/scaler/RNGs. Sem inferência completa no treino e sem polling do assistente durante a espera longa.

Verificação: teste negativo antes da implementação; BCE ponderada exata e normalizada, Edge inalterada, equivalência com peso1, void sem gradiente, original_coarse preservada mesmo quando entrada de denoising=GT; casos diferem somente noLR; treino retomável emCPU e ambos os testes com mesmos pesos. Suíte completa, revisão independente e preflightGPU antes de lançar.
