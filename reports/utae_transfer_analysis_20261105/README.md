# Análise do resultado U-TAE → SegRefiner

Análise posterior dos496 patches do fold5, usando somente predições já salvas. Sem treino, nova inferência do modelo, ajuste de limiar ou seleção de pós-processamento. Os resultados congelados originais foram preservados.

**Conclusão delimitada.** A melhora é consistente para o alvo de parcelas com margens artificiais, em relação à U-TAE colapsada em uma máscara binária. A fusão das classes e a definição do alvo influenciam fortemente a magnitude do ganho. O resultado não demonstra superioridade geral sobre a U-TAE na classificação semântica original.

**Incerteza.** Foram feitas5.000 reamostragens pareadas por patch e por blocos espaciais de5,10 e20km, separados por tile. Os blocos de20km somaram116 unidades, com1–12 patches cada. Contagens de pixels/bordas foram somadas antes de calcular razões; AP/AR mantiveram a média por patch. Coordenadas EPSG2154.

| Métrica | Ganho (p.p.) | IC95% espacial20km (p.p.) |
|---|---:|---:|
| IoU | 3,58 | [3,26; 3,89] |
| Boundary IoU | 7,50 | [6,59; 8,45] |
| Precisão | 5,68 | [5,25; 6,09] |
| Recall | -2,63 | [-2,96; -2,31] |
| AP50 U-TAE | 10,70 | [9,24; 12,14] |
| AR50 | 14,12 | [12,52; 15,71] |

IoU melhorou em468/496 patches; AP50, em430/496. Os quatro tiles tiveram ganhos de IoU, boundary IoU e AP. Os ICs de ganho permaneceram acima de zero nos três tamanhos de bloco; o de recall permaneceu negativo. São ICs marginais e condicionais a um fold/checkpoint. Não demonstram generalização entre folds/seeds ou independência entre blocos.

A importância de considerar dependência espacial é discutida por [Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881). O bootstrap por blocos empregado aqui é uma sensibilidade da incerteza, não uma nova validação cruzada.

**Fusão das classes.** Havia23.238 componentes conectados por classe; a união agrícola1–18 deixou10.704, redução de53,94%. Os1.677 componentes binários com várias classes concentram88,77% da área agrícola prevista.

Preservando os identificadores dos componentes por classe, sem mudar os pixels da união e usando a mesma confiança agrícola U-TAE, o AP diagnóstico foi15,62% e o AR25,54%. Na união binária eram4,77% e7,59%; no SegRefiner,15,47% e21,71%. A diferença de AP SegRefiner − regiões por classe foi−0,16p.p., IC95%20km[−2,05;+1,73]. Não há evidência de AP superior do refinador nesse diagnóstico.

Componentes por classe não são instâncias verdadeiras garantidas: ruído pode fragmentar uma parcela, e parcelas vizinhas da mesma classe podem permanecer juntas. Esse diagnóstico não substitui a baseline congelada nem equivale a U-TAE+PaPs. A [implementação oficial](https://github.com/VSainteuf/utae-paps) distingue U-TAE semântica e o módulo de instâncias PaPs.

A fusão já estava presente nos dois lados da comparação original. Portanto, afeta a entrada/baseline, mas não demonstra sozinha a causa de todo o ganho. Os dados são compatíveis com recuperação de separações perdidas, sem identificar uma fração causal exclusiva.

**Margens e mudança de objetivo.** Foram retirados423.060 pixels de primeiro plano e acrescentados5.592. Das remoções,81,24% corrigiram falsos positivos para o alvo de parcelas;71,02% ocorreram nas margens artificiais. Antes do refinamento,78,52% dos falsos positivos estavam nas margens. Dos pixels retirados dessas margens,231.267 eram agricultura na anotação semântica original.

| Alvo | IoU U-TAE (%) | IoU SegRefiner (%) |
|---|---:|---:|
| Parcelas com margens como fundo |63,32|66,90|
| Agricultura1–18 sem margens artificiais |78,55|73,57|

O refinador adapta a saída para deixar intervalos entre parcelas. Isso pode melhorar a delineação e retirar pixels que continuam agrícolas no alvo semântico. A segunda linha é um diagnóstico binário de cobertura, não mIoU nas20 classes. Foram usadas as anotações originais: não se tornou toda margem codificada==2 positiva, pois ela inclui também pixels originalmente de fundo.

**Controle de afinamento.** Erosões fixas3×3 com1/2 iterações foram aplicadas à coarse original antes de excluir void do GT. Não houve busca de raio ou seleção de um novo método no teste. Todos os APs abaixo usam confiança U-TAE.

| Saída | IoU (%) | Boundary IoU (%) | AP50 (%) | AR50 (%) | Recall (%) |
|---|---:|---:|---:|---:|---:|
| U-TAE binária | 63,32 | 56,57 | 4,77 | 7,59 | 91,97 |
| Erosão1pixel | 68,16 | 63,29 | 10,23 | 13,56 | 84,41 |
| Erosão2pixels | 58,46 | 54,28 | 5,59 | 8,31 | 67,73 |
| SegRefiner | 66,90 | 64,06 | 15,47 | 21,71 | 89,35 |

Erosão1 teve IoU maior:68,16% contra66,90%. A diferença direta SegRefiner − erosão1 foi−1,26p.p., IC95%20km[−1,64;−0,83]. Isso mostra quanto um afinamento simples pode ajudar nesse alvo.

O SegRefiner manteve mais recall e maior AP/AR que erosão1. O ganho direto de AP foi+5,24p.p., IC95%20km[+4,19;+6,34]. A diferença de boundary IoU foi+0,78p.p., com IC[+0,003;+1,59]p.p.: vantagem pequena e limite inferior muito próximo de zero. A erosão não reproduziu o equilíbrio do refinador para reconhecimento/cobertura.

**Implicação científica.** O achado sustentado é a adaptação de uma coarse semântica binarizada ao alvo de parcelas com margens, neste fold. A magnitude de AP depende da representação dos objetos. Os controles por classe e morfológicos devem acompanhar a baseline binária para avaliar contribuição do refinador. Qualquer escolha operacional motivada pelos diagnósticos precisaria ser validada no fold4. Generalização entre folds/seeds e outros produtores requer avaliação adicional.

**Verificações.** Os pontos originais de IoU, precisão, recall, boundary IoU e AP próprio/UTAE foram reproduzidos até1e-12. Em cada patch, o matcher rotulado reproduziu o binário histórico. Revisão independente não encontrou defeitos importantes e verificou que renumerar regiões por ordem espacial muda o AP diagnóstico em0,0p.p. Os hashes das anotações originais, metadados, resultados congelados e script estão em`provenance.json`. Dados por patch e estatísticas suficientes permitem reproduzir a análise.

[Figura](diagnosticos.png) · [PDF](diagnosticos.pdf) · [Dados completos](summary.json)
