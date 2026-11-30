# SegRefiner: pré-treino sintético e ajuste dual80/20 BCE+Edge

Pedido: um único split, sem validação cruzada. Treino folds1–3, validação4, teste5. SegRefinerLR de10bandas.

Reutilizar o pré-treino v2 já verificado:60épocas sintéticas, quatro coarses/patch, modelo daépoca18 escolhido somente porvalidação sintética. Nenhum treino/validação desse pré-treino usa o fold5. Não repetir o pré-treino.

Ajuste novo: cinco apresentações/patch/época, quatro reais e uma sintética forte. Cada apresentação real sorteia HRNet/U-Net2D independentemente, probabilidade0,5; mesmas chaves/gerador do Cascade. Coarses OOF existentes reutilizadas, com dependências indiretas documentadas. BCE1+Edge1 na saída de denoising, sem Sobel/texture adicional. Decoder e sete filtros espectrais extras treináveis, encoderRGB congelado. AdamW novo, LR1e-6/encoder1e-7, WD0, batch3, AMP1024, clip1. Até30épocas, paciência6, min_delta1e-4, schedulerplateau. Sem inferência completa no conjunto de treino a cadaépoca.

Selecionar um checkpoint pela média de IoU e BoundaryIoU nas coarses de ambos os produtores no fold4. Época0 participa. Testar o mesmo checkpoint nas duas fontes do fold5, todos496patches, com inferência nativa determinística de seis passos. Reportar métricas antes/depois, AP com confiança própria/segmentador, alterações úteis/prejudiciais, exportar máscaras/probabilidades e diagnóstico porpatch.

Implementação: ProducerMixedSegRefiner compartilha o agendamento e a auditoria de origem; aplica a normalização/crop do SegRefiner. producer_training seleciona o backend por training.model, mantendo cascade como padrão. Avaliador nativo específico preserva seeds porpatch e registra diagnósticos. Runner separado congela configs/código/provas, preflightGPU, treino retomável, dois testes e relatório.

Testes: programação de fontes alinhada ao Cascade; BCE+Edge e gradientes válidos; encoder congelado e espectrais treináveis; replayCPU de modelo/Adam/scheduler após interrupção; mesmo checkpoint nos dois testes. Revisão independente e suíte completa antes de lançar. Preflight deve confirmar as três fontes, alteração positiva no decoder e nas sete bandas, filtrosRGB imutáveis. Fila separada em segundo plano; sem polling do assistente durante a espera longa.
