# Cascade BCE + Edge no fold 5

Quatro patches sorteados, com imagem RGB, referência e máscaras antes/depois para HRNet e U-Net2D. O refinador usa dez bandas e o checkpoint da época 2.

Semente 20261111. Um patch aleatório por quartil de cobertura agrícola, entre patches com pelo menos 80% de pixels válidos e cobertura de 5% a 95%. A seleção usa apenas a referência.

Verde indica parcela correta, laranja falso positivo, rosa falso negativo e cinza void. Os retângulos ciano mostram a região ampliada. O zoom destaca a janela de 48×48 com mais alterações, e a IoU anotada continua sendo do patch inteiro.

| Patch | Cobertura (%) | HRNet antes | HRNet depois | U-Net2D antes | U-Net2D depois |
|---|---:|---:|---:|---:|---:|
| 40494 | 25.32 | 59.10 | 61.98 | 61.47 | 62.59 |
| 40442 | 32.95 | 57.14 | 57.70 | 57.19 | 58.19 |
| 30103 | 43.71 | 80.95 | 81.32 | 81.74 | 82.06 |
| 20622 | 79.46 | 89.05 | 90.57 | 89.75 | 89.01 |

As máscaras exportadas, imagens e alvos foram conferidos por hash. As IoUs e as contagens de alterações foram conferidas com os resultados originais por patch.

Arquivos completos e ampliados em PNG/PDF, com previews. O gerador e a proveniência permitem reproduzir o painel.

<!-- bce-edge-metrics -->

## Métricas gerais antes e depois

Fold 5 completo com 496 patches. Valores em porcentagem e diferenças em pontos percentuais. AP50 refinado usa confiança própria do Cascade.

| Métrica | HRNet antes | HRNet depois | Δ | U-Net2D antes | U-Net2D depois | Δ |
|---|---:|---:|---:|---:|---:|---:|
| IoU | 72,014 | 72,162 | +0,148 | 71,317 | 71,654 | +0,337 |
| Boundary IoU | 73,513 | 74,011 | +0,498 | 73,020 | 73,692 | +0,672 |
| Precisão | 81,804 | 82,298 | +0,494 | 80,890 | 82,022 | +1,132 |
| Recall | 85,750 | 85,420 | -0,330 | 85,768 | 85,004 | -0,764 |
| AP50 | 37,036 | 37,693 | +0,657 | 33,336 | 35,745 | +2,409 |
| AR50 | 45,477 | 46,582 | +1,105 | 41,420 | 44,419 | +2,998 |

[Tabela em PNG](tabela_metricas.png) · [Tabela em PDF](tabela_metricas.pdf) · [Tabela e painéis em um PDF](paineis_e_metricas.pdf)

Para reproduzir o conjunto, executar `generate_panel.py` e depois `generate_metrics.py`, e unir os PDFs da tabela, painel completo e painel ampliado nessa ordem.
