# Refinamento de máscaras de parcelas agrícolas no PASTIS

**Quando refinar uma máscara melhora a separação entre parcelas vizinhas?**

Código, configurações e resultados do TCC *Avaliação de refinadores de máscaras de segmentação agrícola no conjunto PASTIS*, de **Luka Emanuell Freitas de Souza Gouvêa** (Universidade Federal de Viçosa, 2026).

[Resultados](#resultados) · [Protocolo](#protocolo-experimental) · [Dados e código](#dados-e-código) · [Reprodução](#reprodução) · [Citação](#citação)

[![Comparação visual em três patches do PASTIS. Da esquerda para a direita, imagem RGB mediana, máscara de referência, máscara inicial da HRNet e saídas de CascadePSP, SegRefiner e SAMRefiner++ HyperFree-B.](docs/figuras/refinamento-hrnet.png)](analise_tcc/figuras/complementares/qualitativo_hrnet.pdf)

*Exemplos sobre máscaras iniciais da HRNet. Nas saídas dos refinadores, azul marca pixels corrigidos e vermelho marca novos erros. Consulte também a [comparação sobre NeuroFuser CNN](analise_tcc/figuras/complementares/qualitativo_neurofuser_cnn.pdf).*

## Resultados

- **CascadePSP** melhorou a Boundary IoU, a AP₅₀ e a AR₅₀ nas três origens. A contagem de pares de parcelas fundidas caiu de **27,3% a 38,9%**, conforme o produtor.
- **SegRefiner** aumentou a AR₅₀ de **0,45 a 1,21 p.p.** e reduziu a Boundary IoU e a AP₅₀ nas três origens. O protocolo de seleção reteve os pesos do pré-treino nos cinco folds.
- **SAMRefiner++ HyperFree-B (LoRA)** melhorou a seleção de máscaras candidatas. Em relação ao HyperFree-B congelado, a AP₅₀ subiu de **7,17 a 9,00 p.p.** Em relação às máscaras iniciais, a IoU caiu de **2,16 a 2,34 p.p.** e a contagem de pares fundidos aumentou nas três origens.

### Ganho médio sobre as máscaras iniciais

Valores em pontos percentuais (p.p.), com média dos cinco folds. Valores positivos indicam melhora. Na GTC (*Global Total Error*), o ganho mede a redução do erro.

| Produtor | Refinador | IoU | Boundary IoU | GTC | AP₅₀ | AR₅₀ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HRNet + OCR | CascadePSP | −0,15 | +0,65 | +1,08 | +0,79 | +1,26 |
| HRNet + OCR | SegRefiner | +0,02 | −0,08 | +0,17 | −2,96 | +0,45 |
| HRNet + OCR | SAMRefiner++ HyperFree-B | −2,34 | −1,52 | −4,52 | −14,00 | −11,85 |
| U-Net 2D | CascadePSP | +0,13 | +0,80 | +1,96 | +2,60 | +3,23 |
| U-Net 2D | SegRefiner | +0,05 | −0,10 | +0,37 | −2,03 | +0,92 |
| U-Net 2D | SAMRefiner++ HyperFree-B | −2,21 | −1,53 | −4,46 | −13,06 | −10,85 |
| NeuroFuser CNN | CascadePSP | +0,01 | +0,85 | +2,17 | +3,02 | +3,88 |
| NeuroFuser CNN | SegRefiner | +0,08 | −0,12 | +0,40 | −1,95 | +1,21 |
| NeuroFuser CNN | SAMRefiner++ HyperFree-B | −2,16 | −1,50 | −4,86 | −13,28 | −11,01 |

[![Ganhos de CascadePSP e SegRefiner por produtor e métrica, com média dos cinco folds, intervalos de confiança de 95% e valores individuais por fold.](docs/figuras/ganhos-por-metrica.png)](analise_tcc/figuras/complementares/ganhos_forest.pdf)

*O gráfico apresenta CascadePSP e SegRefiner. O CSV de comparações inclui os três refinadores e seus intervalos de confiança.* [Comparações pareadas (CSV)](analise_tcc/tabelas/parcelas/comparacoes.csv) · [Ganhos por faixa de IoU inicial (PDF)](analise_tcc/figuras/complementares/ganhos_faixas_completo.pdf) · [Análise de fusões (PDF)](analise_tcc/figuras/complementares/analise_fusoes_completa.pdf)

## Protocolo experimental

Os produtores recebem a mediana temporal de dez bandas Sentinel-2 do PASTIS. Cada refinador recebe a mesma imagem e a máscara inicial de interiores de parcelas. As margens derivadas das anotações de instância separam parcelas vizinhas nas máscaras de referência.

| Experimento | Pergunta | Origem das máscaras iniciais |
| --- | --- | --- |
| **I · Avaliação dos refinadores** | Quanto o refinamento altera a máscara inicial? | HRNet + OCR e U-Net 2D, com predições fora da amostra para o ajuste dos refinadores |
| **II · Transferência entre produtores** | Como os refinadores se saem sobre as máscaras de outro produtor? | NeuroFuser CNN, reservada para teste nos mesmos patches do PASTIS |

A avaliação cobre **2.433 patches em cinco folds**. A Boundary IoU usa uma faixa de até dois pixels de cada lado do contorno. AP₅₀ e AR₅₀ usam um limiar de IoU de 50% na correspondência entre componentes. Os IC95% individuais foram estimados em **10.000 réplicas de bootstrap pareado**, com **94 blocos espaciais de 25 km**, estratificação por área e modelos fixos em cada fold.

## Dados e código

| Para consultar | Arquivos |
| --- | --- |
| Métricas por patch e por fold | [Estatísticas por patch (CSV, 13 MB)](analise_tcc/tabelas/parcelas/por_patch.csv) · [Métricas por fold (CSV)](analise_tcc/tabelas/parcelas/metricas_por_fold.csv) |
| Ablações, análise de fusões e sensibilidade ao tamanho dos blocos | [Tabelas e dados](analise_tcc/tabelas/parcelas/) · [Figuras (PDF)](analise_tcc/figuras/complementares/) |
| Código exato de cada execução | [Índice das campanhas](experimentos/README.md) · [Correspondência entre campanhas e tabelas](analise_tcc/tabelas/parcelas/fontes.json) |
| Implementação dos modelos | [HRNet + OCR](parcel_hrnet/) · [U-Net 2D](parcel_unet2d/) · [NeuroFuser CNN](parcel_neurofixer/) · [CascadePSP](parcel_cascade/) · [SegRefiner](parcel_segrefiner/) · [SAMRefiner++](parcel_samrefiner/) |
| Scripts de análise e histórico de desenvolvimento | [Guia de análise](analise_tcc/README.md) · [Diários experimentais](docs/historico/) |

## Reprodução

Para recalcular as comparações pareadas em CPU, execute o comando abaixo na raiz do repositório, com Python e NumPy instalados. O sufixo grava os resultados em arquivos separados, como `analise_tcc/tabelas/parcelas/comparacoes_local.csv`.

```bash
python3 -I analise_tcc/scripts/parcelas/estatistica_pareada.py --sufixo _local
```

O [guia de análise](analise_tcc/README.md) reúne os scripts das demais tabelas e figuras.

Para repetir o treinamento e a inferência, use o código congelado em `experimentos/<série>/<campanha>/code/`. O guia de reprodução descreve as campanhas, o ambiente Docker com GPU NVIDIA, a preparação dos dados e a verificação dos pesos por SHA256. O PASTIS e os pesos pré-treinados são obtidos nas fontes indicadas no guia. As máscaras intermediárias, os checkpoints treinados e os logs ficam nas saídas locais das campanhas. [Guia de reprodução](reproducao/README.md)

## Citação

> GOUVÊA, Luka Emanuell Freitas de Souza. **Avaliação de refinadores de máscaras de segmentação agrícola no conjunto PASTIS**. 2026. Trabalho de Conclusão de Curso, Universidade Federal de Viçosa, Viçosa, MG, 2026.

Os metadados do TCC e as referências dos métodos estão em [CITATION.cff](CITATION.cff). O código próprio usa a licença [MIT](LICENSE). Os componentes de terceiros mantêm suas respectivas licenças.
