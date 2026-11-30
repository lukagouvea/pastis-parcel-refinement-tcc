# HyperFree-B + LoRA supervisionado por ground truth

Cinco splits oficiais de todas as parcelas do PASTIS. O controle é HyperFree-B congelado. O outro braço ajusta apenas a última camada da cabeça de IoU com LoRA de posto 4 e alpha 1. As três máscaras candidatas e o encoder permanecem congelados.

O GT da partição de treino é a única referência da loss de ranking. A coarse fornece o prompt de caixa. A mistura de prompts segue o HyperFree-H anterior: quatro apresentações reais OOF por patch, com HRNet e U-Net 2D sorteadas 50/50, e uma apresentação sintética forte regenerada por época. Não há braço coarse_rank. Na validação e no teste as coarses são reais e recebem os mesmos prompts do Huge. Seleção pelo desempenho na validação HRNet/U-Net 2D, com época zero elegível. NeuroFuser CNN somente no teste de transferência.

Dez bandas medianas Sentinel-2. O protocolo mantém resolução de entrada do encoder, FP32, prompts, gerador, folds, seeds, ranking, grade de learning rate e métricas da campanha HyperFree-H. Comparar o GT-rank dos dois tamanhos com os seus controles congelados. Os embeddings e os candidatos desta campanha são calculados pelo Base, com cache próprio.

O checkpoint dos autores está pinado na revisão 44db79b e o preflight confere o SHA-256. Os modos tests, prepare, smoke e run estão em launch.sh. Status, logs, checkpoints do adaptador, máscaras, probabilidades, métricas por fold e por patch e hashes são gerados nesta pasta.
