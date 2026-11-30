# Antes/depois: quatro patches reais do fold 5

Painel completo com os mesmos quatro patches para HRNet e U-Net2D. Cada linha mostra RGB, referência, coarse original e resultados SegRefiner/CascadePSP para os dois produtores. Refinadores de dez bandas treinados e selecionados com coarses sintéticas; nenhum novo treino ou ajuste foi executado.

Cores: verde = parcela corretamente predita; laranja = falso positivo; rosa = falso negativo; cinza = void ignorado; fundo escuro = fundo correto. Na referência, verde indica parcela. Os retângulos ciano delimitam as regiões ampliadas.

Seleção reproduzível (seed42): um patch aleatório de cada quartil de cobertura agrícola do GT, entre patches com pelo menos80% de pixels válidos e cobertura agrícola entre5% e95%. As predições não participam dessa seleção. Ampliações48×48 destacam regiões com maior quantidade de alterações dos modelos; esse recorte é diagnóstico, não uma medida de desempenho geral. IoU anotada é sempre do patch inteiro.

| Patch | Cobertura agrícola (%) | HRNet IoU | + SegRefiner | + CascadePSP | U-Net2D IoU | + SegRefiner | + CascadePSP |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20595 | 9.38 | 33.32 | 33.20 | 33.00 | 37.17 | 37.19 | 37.47 |
| 20299 | 36.81 | 60.79 | 60.89 | 60.82 | 59.27 | 59.27 | 59.37 |
| 30489 | 48.98 | 74.99 | 75.08 | 74.75 | 75.23 | 75.27 | 75.38 |
| 10018 | 60.18 | 79.67 | 79.65 | 80.52 | 79.32 | 79.60 | 79.94 |

Arquivos: `painel_completo.png/pdf`, `painel_ampliado.png/pdf`; previews para leitura rápida. `provenance.json` registra seleção, recortes, IoUs, fontes e hashes das imagens/máscaras verificadas. `generate_panel.py` reproduz os painéis usando apenas os exports originais.
