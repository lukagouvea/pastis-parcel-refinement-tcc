# Figuras para o TCC

Este guia documenta as figuras originais 01–05. As figuras adicionais 07, 08 e 10, sua integração ao texto, os dados utilizados e os complementos que exigem outros artefatos estão em [AMPLIACAO_E_PENDENCIAS.md](AMPLIACAO_E_PENDENCIAS.md).

Cinco figuras em SVG, com fundo branco, rótulos breves e sem título ou legenda extensa dentro da imagem. Todas foram dimensionadas para aproximadamente **16 cm de largura**. As explicações abaixo podem ser adaptadas para as legendas do TCC.

| Arquivo | Inserção sugerida |
| --- | --- |
| `01_amostra_pastis.svg` | Seção 2.3 |
| `02_serie_temporal_mediana.svg` | Seção 2.2.1 ou 3.2 |
| `03_mascaras_iniciais.svg` | Seção 2.3 ou 3.3 |
| `04_cascadepsp_adaptacao_espectral.svg` | Seção 3.5.1 |
| `05_ganhos_perdas_iou.svg` | Seção 4.1 |

## Legendas sugeridas

**1. Apresentação de uma amostra PASTIS.** Representações do patch 30052: (a) composição RGB mediana, (b) referência semântica multiclasse, (c) identificação de parcelas por instância e (d) máscara binária de milho, obtida pela seleção da classe 3. Os painéis apresentam o mesmo recorte de 128 × 128 pixels e a mesma orientação. Na referência multiclasse, as cores indicam classes; no painel de parcelas, indicam instâncias, sem relação com as classes agrícolas. Na máscara binária, todos os rótulos diferentes de 3, inclusive 19, são negativos.

**2. Série temporal e composição mediana.** Quatro observações exemplificativas do patch 30052 e a composição mediana calculada sobre suas 46 datas completas, por banda e por pixel. São exibidas as bandas B04, B03 e B02 nos canais vermelho, verde e azul. Os limites de contraste P2–P98, calculados separadamente por canal na composição mediana, foram aplicados também às datas individuais. A figura exemplifica a distinção entre a série disponível aos produtores temporais e sua redução temporal usada nos refinadores; a mediana não foi calculada apenas com as quatro imagens exibidas.

**3. Máscaras iniciais dos segmentadores.** Composição RGB mediana, referência binária e máscaras iniciais produzidas por U-TAE, U-Net 3D e U-Net 2D para o mesmo patch 30052. O amarelo representa milho e o fundo claro representa todos os demais pixels. São previsões existentes, sem refinamento ou alterações para a ilustração. RGB e referência foram comparados pixel a pixel e são idênticos nas três origens.

**4. Adaptação espectral do CascadePSP.** Esquema simplificado da entrada de dez bandas medianas e três canais de máscaras na primeira convolução. Azul identifica parâmetros congelados e laranja, parâmetros treináveis. As conexões RGB e das máscaras permanecem congeladas; somente as conexões das sete bandas extras são treináveis nessa camada, com pesos inicializados em zero. As demais camadas do encoder ResNet-50 e suas estatísticas de BatchNorm ficam congeladas; PSP e decoder são treináveis. A imagem de dez bandas também alimenta as fusões espectrais finais do decoder. Os pesos são reutilizados nas três passagens da rede. As três máscaras de entrada dependem da passagem: `[C,C,C]`, `[C,S8,S8]` e `[C,S8₂,S4]`. O esquema omite os blocos internos, os atalhos de features e a realimentação entre passagens para concentrar a leitura na adaptação espectral; os dois blocos rotulados X representam a mesma imagem.

**5. Ganhos e perdas de IoU após o refinamento.** Diferenças pareadas entre a IoU refinada e a inicial, em pontos percentuais, agrupadas pela origem da máscara. Círculos representam folds; losangos e barras indicam a média e o desvio padrão amostral das diferenças entre folds. Valores positivos representam ganho e negativos representam perda. O SegRefiner sobre U-TAE dispõe de três folds concluídos; as outras configurações possuem cinco. Para o CascadePSP, os resultados sobre U-TAE e U-Net 3D são aplicações por transferência dos refinadores ajustados sobre U-Net 2D, sem ajuste adicional nessas origens. As métricas são agregadas dentro de cada fold antes do cálculo das diferenças. As coortes de patches são as de cada origem e não devem ser interpretadas como uma única coorte pareada entre os três produtores.

**Fonte sugerida nas cinco figuras:** elaboração própria a partir do PASTIS e dos experimentos do trabalho.

## Origem e fidelidade dos dados

- Dados originais: `/workspace/pastis/PASTIS`, patch 30052. Série de 46 observações de 20/09/2018 a 25/10/2019; dez bandas por observação.
- RGB: mediana de todas as datas e composição B04/B03/B02; P2–P98 espacial por canal. O RGB coincide exatamente com o já usado nos relatórios das três origens.
- Referência semântica: primeiro canal de `ANNOTATIONS/TARGET_30052.npy`. A classe positiva é milho (3); todas as demais, inclusive 19, são negativas. A referência binária contém 1.896 pixels positivos.
- Parcelas: `INSTANCE_ANNOTATIONS/INSTANCES_30052.npy`. As cores são apenas identificadores visuais, reutilizados em parcelas não contíguas; parcelas contíguas recebem cores diferentes. Os IDs originais estão preservados no arquivo de apoio. Não são classes semânticas nem novas instâncias inferidas a partir da máscara.
- Máscaras iniciais: arquivos retidos em `pastis-refinement/reports/promptmoe_comparison_20261008/data/samples/{origem}/30052.npz`, campos `coarse`. Nenhuma máscara foi corrigida, suavizada ou recriada.
- Ganhos: `pastis-refinement/reports/refinement_comparison_20261008/tables/metrics_per_fold.json`, campos `coarse_iou` e `refined_iou`; o cálculo é `100 × (IoU_refinada − IoU_inicial)` por fold, com DP amostral (`ddof=1`). São as campanhas medianas SegRefiner ajustado, CascadePSP RGB e CascadePSP de dez bandas com conexões espectrais treináveis.
- Política binária da avaliação: classe 3 positiva, inclusive rótulo 19 entre os negativos e todos os pixels avaliados. Os checkpoints históricos foram selecionados com a política antiga, que excluía 19; foram reutilizados, sem treino ou nova seleção, na avaliação consolidada usada aqui.
- Os resultados e os experimentos existentes foram preservados. Esta entrega apenas lê dados e produz figuras e arquivos de apoio.

Referências oficiais: [PASTIS](https://github.com/VSainteuf/pastis-benchmark), [nomenclatura das classes](https://github.com/VSainteuf/pastis-benchmark/blob/main/documentation/label_names.json) e [leitura das anotações semânticas e de instâncias](https://github.com/VSainteuf/pastis-benchmark/blob/main/code/dataloader.py). Os nomes em português são traduções para apresentação; os IDs originais são mantidos.

## Formato e uso

Os cinco arquivos principais são SVGs autossuficientes, sem imagens ou fontes vinculadas a caminhos externos. Textos, mapas de classes, parcelas, máscaras, diagrama e gráfico são vetoriais. As imagens RGB de satélite são os dados raster originais de 128 × 128 pixels, incorporados dentro do SVG, com exibição sem interpolação; não houve aumento artificial de resolução. O texto permanece editável e usa DejaVu Sans.

Use diretamente os arquivos `.svg` no TCC. As imagens `.png` em `previas/` servem para inspeção. Se a ferramenta de edição do TCC exigir conversão, preserve a proporção e evite capturas de tela. As legendas extensas e a fonte devem ser colocadas no documento, fora da figura.

## Arquivos de apoio e reprodução

- `previas/`: prévias PNG das cinco figuras.
- `dados/amostra_30052.npz`: RGB, classes, instâncias, referência binária, máscaras iniciais e RGB das datas exibidas.
- `dados/datas_30052.json`: lista completa de datas, seleção exibida e procedimento de visualização.
- `dados/ganhos_iou_por_fold.csv`: as 43 diferenças pareadas de IoU.
- `dados/ganhos_iou_resumo.csv`: nove médias e DPs amostrais.
- `dados/manifesto.json`: fontes locais, hashes SHA-256 e verificações de integridade dos SVGs e das amostras.
- `scripts/gerar_figuras.py`: geração a partir dos dados existentes, usando Python, NumPy e Matplotlib.

Para reproduzir neste ambiente:

```bash
python /workspace/figuras_tcc/scripts/gerar_figuras.py
```

O comando regenera os SVGs, as prévias, os dados de apoio e `/workspace/figuras_tcc.zip`. O ZIP é verificado por CRC e deve conter exatamente cinco arquivos SVG.
