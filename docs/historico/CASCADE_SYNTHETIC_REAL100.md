# Cascade: pré-treino sintético e ajuste somente com coarses reais

Pedido: reutilizar o pré-treino sintético do melhor Cascade e ajustar com BCE+Edge, 100% coarses reais OOF e sorteio independente HRNet/U-Net2D com probabilidade 0,5. Reutilizar os caches existentes, conforme autorização anterior.

Comparação controlada com cascade_mixed_losses_20261111/cases/bce_edge: mesmo checkpoint sintético BCE da época43 de60, dez bandas, seed42, cinco apresentações por patch/época (7.275 amostras). A quinta apresentação, antes sintética, agora sorteia uma coarse real. Os quatro primeiros sorteios continuam idênticos. A proporção 50/50 é uma probabilidade, não uma imposição de contagens exatamente iguais.

Folds1–3 treino,4 validação,5 teste. Adam novo LR2.25e-5, WD1e-4, batch4, AMP e clip1. BCE+Edge1:1 nas seis saídas; até30épocas, paciência6, min_delta1e-4, mesmo scheduler. A época0 participa da seleção pela média de IoU e BoundaryIoU dos dois produtores no fold4. Testar o mesmo checkpoint em ambos os produtores do fold5; AP própria e auxiliar com confiança do produtor, transições úteis e prejudiciais por pixel. Preservar as dependências indiretas conhecidas do OOF existente nas provas.

Implementação: modo explícito real_only preserva o padrão80/20. Os cinco slots usam máscaras e probabilidades reais alinhadas; aggressive_mask não é chamado e synthetic_records deve estar vazio. Auditoria refaz os sorteios e exige cobertura de todos os slots. A checagemGPU exige os dois produtores e rejeita qualquer fonte sintética. O relatório final compara antes/depois e o ajuste anterior80/20.

Validação: teste negativo antes da implementação, testes de origem/alinhamento/replay e ausência de geração sintética, treino e teste dos dois produtores com pesos sintéticos iniciais, rejeição de fontes indevidas. Suíte completa e revisão independente antes da campanha; checagemGPU e primeiros lotes antes de deixar a fila autônoma, sem polling do assistente durante a espera longa.
