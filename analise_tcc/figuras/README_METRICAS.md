# Figuras científicas das métricas

Figuras elaboradas em **13/10/2026**, com AP e AR acrescentadas em **22/10/2026**, para ilustrar métricas de segmentação binária e de correspondência por componentes conexos. P designa a predição e G a referência; as células representam pixels. Todos os exemplos são sintéticos.

## Arquivos

| Métrica | SVG vetorial | PDF vetorial para LaTeX | O que a figura demonstra |
|---|---|---|---|
| IoU | [maskiou.svg](maskiou.svg) | [maskiou.pdf](maskiou.pdf) | Interseção dividida pela união das áreas positivas |
| Boundary IoU | [boundaryiou.svg](boundaryiou.svg) | [boundaryiou.pdf](boundaryiou.pdf) | Interseção e união das faixas dos dois lados do contorno, com tolerância de dois pixels |
| GTC | [gtc.svg](gtc.svg) | [gtc.pdf](gtc.pdf) | Associação de componentes, erros locais e ponderação por área predita |
| Recall | [recall.svg](recall.svg) | [recall.pdf](recall.pdf) | Interseção dividida pela área positiva da referência |
| Precision | [precision.svg](precision.svg) | [precision.pdf](precision.pdf) | Interseção dividida pela área positiva da predição |
| AP | [ap.svg](ap.svg) | [ap.pdf](ap.pdf) | Ordenação por escore, correspondência por componentes e área sob a envoltória de precisão |
| AR | [ar.svg](ar.svg) | [ar.pdf](ar.pdf) | Fração de componentes de referência recuperados em cada limiar de IoU |

Os SVGs usam formas, contornos, hachuras e glifos vetoriais, com fundo branco e sem imagens rasterizadas incorporadas. Os textos e as fórmulas usam Latin Modern, gerados pelo LaTeX com o mesmo pacote `lmodern` do documento. Nos SVGs, os glifos são convertidos em caminhos para preservar a tipografia em outros computadores; nos PDFs, as fontes são incorporadas. Para alterar cores, máscaras ou fórmulas, editar e executar [gerar_metricas.py](gerar_metricas.py) para IoU, Boundary IoU, GTC, Recall e Precision ou [gerar_ap_ar.py](gerar_ap_ar.py) para AP e AR. Cada SVG contém título e descrição acessíveis.

## Convenções visuais

- **Verde:** interseção entre predição e referência, isto é, verdadeiros positivos (TP).
- **Azul com hachuras diagonais:** falsos positivos (FP), área positiva apenas na predição.
- **Ocre com pontos:** falsos negativos (FN), área positiva apenas na referência.
- **Fundo claro:** verdadeiros negativos (TN), área negativa nas duas máscaras.
- **Contorno azul contínuo:** máscara predita P.
- **Contorno ocre tracejado:** máscara de referência G.

As figuras de IoU, Recall e Precision usam a mesma máscara. A primeira coluna apresenta as regiões classificadas; a segunda destaca a interseção; a terceira destaca a área do denominador. Nas duas últimas colunas, os contornos ficam neutros para destacar a área usada na razão. A legenda impressa identifica somente P, G e a interseção.

A figura de Boundary IoU mostra, na primeira linha, as faixas da predição e da referência em grades separadas. Na segunda linha, o verde destaca a interseção, e a união inclui também as áreas exclusivas de cada faixa, em azul hachurado e ocre pontilhado. A composição adapta a Figura 5 de Cheng et al. (2021) às faixas dos dois lados do contorno usadas no TCC. [Artigo original](https://openaccess.thecvf.com/content/CVPR2021/papers/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.pdf)

## Contagens internas do gerador

Os valores abaixo documentam a conferência matemática das máscaras usadas nos desenhos. As figuras apresentam somente as fórmulas gerais.

### IoU, Recall e Precision

A grade tem **8 × 10 = 80 pixels**. A referência tem 30 pixels positivos e a predição tem 25:

| Contagem | Pixels |
|---|---:|
| TP | 16 |
| FP | 9 |
| FN | 14 |
| TN | 41 |
| Total | 80 |

$$
\mathrm{IoU}=\frac{TP}{TP+FP+FN}=\frac{16}{39}\approx0{,}4103.
$$

$$
\mathrm{Recall}=\frac{TP}{TP+FN}=\frac{16}{30}\approx0{,}5333.
$$

$$
\mathrm{Precision}=\frac{TP}{TP+FP}=\frac{16}{25}=0{,}6400.
$$

As contagens são por pixel e os valores estão na escala 0–1. Na apresentação em escala 0–100, correspondem a 41,03; 53,33 e 64,00, respectivamente. Os exemplos têm denominadores positivos. A implementação do benchmark limita os denominadores inferiormente a 1 nos casos degenerados.

### GTC

A grade tem **8 × 15 = 120 pixels** e dois componentes preditos separados, associados à referência pela maior interseção com conectividade 4. O primeiro apresenta excesso de área predita; o segundo apresenta omissão de área de referência.

Sejam $A_i$ a área do componente predito, $B_i$ a área do componente de referência associado e $I_i$ a interseção:

$$
OC_i=1-\frac{I_i}{\max(B_i,1)},\qquad
UC_i=1-\frac{I_i}{A_i},\qquad
TC_i=\sqrt{\frac{OC_i^2+UC_i^2}{2}}.
$$

| Componente | $A_i$ | $B_i$ | $I_i$ | $OC_i$ | $UC_i$ | $TC_i$ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 24 | 16 | 16 | 0,0000 | 0,3333 | 0,2357 |
| 2 | 9 | 16 | 9 | 0,4375 | 0,0000 | 0,3094 |

$$
\mathrm{GTC}=\frac{\sum_i A_iTC_i}{\sum_i A_i}
\approx\frac{24\times0{,}2357+9\times0{,}3094}{24+9}
\approx0{,}2558.
$$

O resultado com precisão completa é **0,2557905212**, equivalente a 25,58 na escala 0–100. GTC menor indica menor erro. O fator **1/2** dentro da raiz corresponde à formulação normalizada usada nos experimentos atuais. O gerador calcula os valores sem arredondamento intermediário; quatro casas são usadas na documentação das contagens.

Na figura, $G_i$ designa o componente de referência associado a $P_i$. As equações escrevem diretamente as áreas $|P_i|$, $|G_i|$ e $|P_i\cap G_i|$, equivalentes a $A_i$, $B_i$ e $I_i$ neste guia.

Na avaliação real, o somatório reúne os componentes preditos de todos os patches do fold. A implementação permite associar diferentes componentes preditos ao mesmo componente de referência. Patches sem área positiva predita têm peso zero na GTC de um fold com alguma predição positiva; quando a área predita do fold inteiro é zero, o código aplica sua convenção específica. Interpretar GTC junto com IoU e Recall, conforme a [análise experimental](../ANALISE_EXPERIMENTOS_E_DIRETRIZES_TCC.md).

### AP e AR

As duas figuras compartilham uma grade de **11 × 19 pixels**, com quatro componentes de referência e quatro preditos. A conectividade é **8**, conforme o padrão de `measure.label` no [script fornecido](../compute_ap_ar_fast.py); a GTC mantém sua conectividade 4. Os índices de P nas novas figuras seguem a ordenação por escore, para facilitar a leitura; os identificadores espaciais internos não são exibidos.

| Ordem | Escore médio aproximado | Referência | Área predita | Área de referência | Interseção | IoU aproximada |
|---|---:|---|---:|---:|---:|---:|
| P₁ | 0,95 | G₁ | 12 | 12 | 12 | 1,0000 |
| P₂ | 0,90 | sem par | 9 | — | 0 | 0,0000 |
| P₃ | 0,80 | G₂ | 12 | 16 | 12 | 0,7500 |
| P₄ | 0,70 | G₃ | 9 | 16 | 9 | 0,5625 |

G₄ tem 16 pixels e não possui predição sobreposta. Os escores são constantes dentro de cada componente e servem apenas ao exemplo; não são saídas de modelos treinados. A função usa `ε=1e-8` nos denominadores. As figuras exibem frações e decimais desconsiderando esse efeito numérico.

Para **IoU > 0,5**, a sequência é TP, FP, TP, TP, com contagens por componente:

- Precisão acumulada: `1; 1/2; 2/3; 3/4`.
- Revocação acumulada: `1/4; 1/4; 2/4; 3/4`.
- Envoltória de precisão: `1; 3/4; 3/4; 3/4`.
- AP: `(1/4)×1 + (1/4)×(3/4) + (1/4)×(3/4) = 0,625`.
- AR por limiar: `3/4 = 0,75`.

Para **IoU > 0,75** ou **IoU > 0,9**, somente P₁ ↔ G₁ é aceito, e AP e AR são `1/4 = 0,25`. A condição é estrita: a IoU de P₃/G₂ não supera 0,75. A figura AR apresenta uma coluna por limiar e não representa uma média automática. O retorno `ars` do script contém a revocação final para cada limiar; uma média entre limiares exige redução posterior. Tampouco há agregação entre patches ou folds no script.

O gerador calcula associações e curvas a partir das máscaras desenhadas. A opção `--check-source` também executa a função original para verificar os três limiares, máscaras vazias e a rejeição de um par com IoU exatamente 0,5.

## Proveniência e referências

A referência para as quatro figuras originais é a implementação efetivamente utilizada nos experimentos: [four_metrics.py](../experimentos/experimentos_pastis_refinamento_20261013/pastis-refinement/reports/refinement_comparison_20261008/scripts/four_metrics.py). O gerador importa esse módulo e confere suas contagens, IoU, Recall, Precision e GTC antes de exportar as figuras. Para AP e AR, a referência executável é [compute_ap_ar_fast.py](../compute_ap_ar_fast.py). Nenhum resultado de AP/AR do PASTIS foi acrescentado nesta edição.

As definições conceituais de AP e AR são apoiadas por Everingham et al. (2015), [PASCAL VOC: A Retrospective](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/pubs/everingham15.html), e Hosang et al. (2016), [What Makes for Effective Detection Proposals?](https://arxiv.org/abs/1502.05082). Chaves BibTeX: `everingham2015_voc` e `hosang2016_proposals`. A seção 3.6 distingue a AR média entre limiares, descrita na literatura, das saídas por limiar do código local.

Para contextualizar a avaliação de campos agrícolas, a bibliografia do projeto contém Long et al., *Delineation of agricultural fields using multi-task BsiNet from high-resolution satellite images*, 2022, DOI **10.1016/j.jag.2022.102871**, chave `gtc`. [Artigo original](https://www.sciencedirect.com/science/article/pii/S1569843222000735). A figura GTC descreve explicitamente a formulação normalizada da implementação local. Ao escrever o capítulo, distinguir essa implementação da formulação do artigo e conferir a correspondência antes de atribuir a equação diretamente à publicação.

Legendas podem indicar **“Fonte: elaborado pelo autor”**, pois os desenhos e exemplos são originais. As referências conceituais devem acompanhar a definição das métricas no texto científico.

## Inclusão no LaTeX

Usar os PDFs vetoriais com o `\includegraphics` já disponível no projeto. Exemplo:

```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=\textwidth]{figuras/maskiou.pdf}
  \caption{Representação do cálculo da IoU: máscaras predita e de referência,
  interseção e união das áreas positivas.}
  \label{fig:diagrama_iou}
  \legend{Fonte: elaborado pelo autor.}
\end{figure}
```

Sugestões para as demais legendas:

- **GTC:** “Representação da GTC normalizada e da ponderação dos erros por área predita.”
- **Recall:** “Representação do cálculo de Recall: razão entre a interseção e a área positiva da referência.”
- **Precision:** “Representação do cálculo de Precision: razão entre a interseção e a área positiva da predição.”

Usar largura próxima à largura do texto para preservar a legibilidade dos desenhos e das fórmulas. As grades são esquemáticas; as figuras são aplicáveis a qualquer classe positiva de uma segmentação binária.

## Regeneração

Na raiz do projeto, com Python 3, NumPy, SciPy, Matplotlib e LaTeX com o pacote `lmodern` instalados:

```bash
python3 figuras/gerar_metricas.py
```

Para produzir também PNGs de inspeção em uma pasta temporária, usando `pdftoppm` (Poppler):

```bash
python3 figuras/gerar_metricas.py --preview-dir /tmp/tcc_metricas_preview
```

O comando atualiza os cinco SVGs e seus PDFs correspondentes. Para regenerar apenas a figura da Boundary IoU, acrescentar `--boundary-iou-only`.

Para gerar apenas as duas figuras novas, reutilizando as cores, a tipografia e o exportador do gerador original:

```bash
python3 figuras/gerar_ap_ar.py --preview-dir /tmp/tcc_ap_ar_preview
```

Para conferir também contra o script original, acrescentar `--check-source`; essa opção requer PyTorch e scikit-image. Na edição de 22/10/2026, a conferência usou um ambiente temporário em `/tmp/tcc-ap-ar-venv`, com PyTorch 2.5.1+cpu e scikit-image 0.26.0, sem alterar o ambiente do projeto.
