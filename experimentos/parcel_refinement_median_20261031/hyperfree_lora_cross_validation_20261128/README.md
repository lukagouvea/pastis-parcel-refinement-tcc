# Validação cruzada do HyperFree-H com SAMRefiner++ LoRA

Campanha de delineamento de parcelas do PASTIS, com as cinco rotações oficiais e os mesmos 2.433 patches avaliados no LoRA anterior. O HyperFree-H usa a mediana temporal das dez bandas Sentinel-2, o protocolo espectral FP32 e os pesos validados na campanha anterior. O rótulo 19 fica fora das métricas.

- Treino com caixa. Cada patch da partição de treino tem cinco apresentações por época. Quatro coarses reais vêm de HRNet/U-Net 2D por sorteio determinístico 50/50 e uma vem da perturbação forte aggressive_compositions_v1, regenerada a cada época a partir do GT de treino. A proporção é 80/20 exata entre reais e sintéticas e 40/40/20 em média entre produtores.
- Comparação entre HyperFree-H congelado, LoRA com ranking por IoU da coarse e LoRA com ranking por IoU com o GT. Como as sintéticas vêm do GT, coarse_rank usa GT indiretamente para gerar 20% das coarses e usa GT de validação na seleção.
- Adaptação apenas da última camada da cabeça de IoU, com posto 4 e alpha 1. O encoder e a geração de propostas são congelados. Mantém SGD, LRs 0,001/0,01/0,1, até 20 épocas e paciência 5.
- Seleção por IoU e Boundary IoU nas coarses reais de HRNet e U-Net 2D da validação. A época zero é elegível. Para selecionar e testar, ambos recebem os mesmos prompts de ponto, caixa e máscara do split correspondente do LoRA anterior, com uma iteração.
- Teste com as coarses reais dos dois produtores e NeuroFuser CNN apenas como transferência. IoU, Boundary IoU, GTC, precisão, recall, AP50/AR50 por tamanho e alterações de pixels. AP primário usa a confiança do HyperFree e AP auxiliar, a confiança do produtor.

Os valores históricos do SAM ViT-B servem de referência externa. A nova mistura 80/20 também muda o treinamento dos adaptadores em relação àquele experimento.

O cache em disco conserva embeddings FP32 por patch e os vetores compactos de candidatos por fonte e época. A leitura dos dados de avaliação de cada split ocorre depois da seleção daquele split. As coarses OOF existentes preservam as dependências indiretas do benchmark original.

O launcher possui os modos prepare, tests, smoke, verify e run. Smoke testa o encoder de dez bandas, a sensibilidade a uma banda SWIR, a equivalência do decoder nativo, os gradientes do LoRA e a invariância das máscaras candidatas. O ajuste completo só começa no modo run. A saída contém seleção por split, métricas por patch e por fold, médias ± DP amostral, máscaras e probabilidades, com hashes.

Na cópia local do encoder congelado, as duas somas de posição relativa na atenção reaproveitam o buffer de scores em FP32. As somas mantêm a ordem original e foram verificadas por igualdade bit a bit. Os tensores multiescala intermediários são liberados após cada codificação para reduzir o uso de VRAM.
