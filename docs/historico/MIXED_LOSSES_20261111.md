# Comparação de GDL e BCE + Edge

Executar o protocolo do Cascade anterior com duas perdas. Dez bandas, mediana temporal, treino nos folds 1–3, validação no 4 e teste no 5. Por patch e época, quatro apresentações reais sorteiam independentemente HRNet/U-Net2D com probabilidade 0,5, e uma apresentação usa a mesma corrupção sintética agressiva. Usar os datasets OOF existentes conforme solicitado, com a dependência indireta do fold 5 registrada.

Ambos os casos começam no checkpoint sintético selecionado na época 43, com otimizador novo. Adam, LR 2,25e-5, weight decay 1e-4, batch 4, AMP, clip 1, semente 42. Até 30 épocas com paciência 6 e min_delta 1e-4. O checkpoint inicial participa da seleção. O critério é a média de IoU e Boundary IoU dos dois produtores no fold 4. A GDL é binária, com pesos inversos ao quadrado do volume das classes. BCE + Edge usa os coeficientes originais 1 e 1. Supervisionar as seis saídas.

O código reutiliza o treinador anterior, com seleção explícita da loss aplicada também na validação, teste e preflight. Ambos os treinos terminam antes dos quatro testes. Cada caso guarda as métricas e as transições de pixels por patch e época. O relatório final compara os dois casos e a referência BCE anterior. Cada campanha congela código, configuração e proveniência em uma pasta própria no SSD.

Verificação prevista com testes das perdas e seus gradientes, integração do treino com ambas, identificação da loss no preflight, ordenação da fila, regressão existente e teste curto na GPU. Depois da revisão, iniciar a fila e conferir os primeiros batches.

A implementação passou em 243 testes ordinários e 7 de arquivamento. A revisão apontou que a verificação da comparação precisava conferir também os resultados concluídos. A correção foi reproduzida em dois testes que alteram um relatório e um resumo de treino selados, e a suíte completa passou após a correção.

A campanha foi preparada e iniciada em 11/11/2026 em `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_mixed_losses_20261111`. A GDL passou no preflight GPU com as três fontes, uma atualização finita do otimizador e atualização das sete bandas adicionais. A avaliação inicial reproduziu a média geométrica 0,7220865024115037 do experimento BCE, confirmando o ponto de partida comum.

O progresso fica em `pipeline_status.json`. Os casos individuais ficam em `cases/gdl` e `cases/bce_edge`, os logs em `logs`, e o relatório final será gravado em `README.md` e `summary.json`. A fila executa GDL, BCE + Edge, os quatro testes no fold 5 e o relatório. O processo controlador está desacoplado da sessão interativa.
