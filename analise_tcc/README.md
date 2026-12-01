# Análise do TCC: tabelas e figuras

Esta pasta reproduz a estrutura de `tabelas/` e `figuras/` do texto do TCC.
Os scripts resolvem os caminhos a partir dela (`Path(__file__).parents[...]`)
e leem as avaliações das campanhas em
`/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/` dentro do contêiner.
As saídas versionadas são exatamente as usadas no texto.

Para os scripts que leem as campanhas, exporte `PASTIS_ROOT` com a pasta de
dados do seu computador, conforme o [guia de reprodução](../reproducao/README.md).
Execute a partir de `analise_tcc/`, na imagem do projeto:

```bash
docker run --rm -v "$PWD":/a -w /a \
  --mount "type=bind,src=$PASTIS_ROOT,dst=/mnt/ssd1tb/pastis,readonly" \
  --entrypoint /opt/venv/bin/python pytorch-tensorflow-gpu:latest scripts/parcelas/<script>.py
```

## Tabelas (`tabelas/parcelas/`)

Ordem: `importar_segrefiner.py <campanha>` e `importar_hyperfree.py <campanha>`
(consolidam as avaliações em `por_patch.csv`) → `estatistica_pareada.py` →
`faixas_qualidade.py` → `sensibilidade_blocos.py` → `resultados_principais.py`
→ `apendices.py` → `graficos_ganhos.py`. `agregacao.py` é o módulo comum.

Saídas medidas rodando cada script numa cópia desta pasta (2026-11-30):

| Script | Escreve | Reprodução |
|---|---|---|
| `scripts/parcelas/estatistica_pareada.py` | `comparacoes.csv`, `estatistica.json`, `transferencia_contraste.csv`, `metricas_por_fold.csv` | idêntica até 10⁻¹⁵ (arredondamento) |
| `scripts/parcelas/faixas_qualidade.py` | `faixas_qualidade.csv` | idêntica até 10⁻¹⁵ |
| `scripts/parcelas/sensibilidade_blocos.py` | `sensibilidade_blocos.csv` | idêntica até 10⁻¹⁵ |
| `scripts/parcelas/resultados_principais.py` | `principal.tex`, `transferencia.tex`, `ablacao_samrefiner.tex` | byte a byte |
| `scripts/parcelas/apendices.py` | `resultados_por_fold.tex`, `ganhos_por_fold.tex`, `ap_ar_faixas.tex`, `sensibilidade_blocos.tex` | byte a byte |
| `scripts/parcelas/graficos_ganhos.py` | `figuras/complementares/ganhos_faixas*`, `ganhos_forest` | regeneradas (não comparadas visualmente) |
| `scripts/parcelas/importar_*.py` | `por_patch.csv`, `fontes.json`, `verificacao.json` | não reexecutados |
| `scripts/gerar_analise_fusoes.py` | `analise_fusoes.csv`, `figuras/complementares/analise_fusoes*` | não reexecutado |
| `scripts/gerar_correlogramas.py` | `correlogramas_metricas.csv`, `blocos_resumo.json`, figuras de correlograma | não reexecutado |
| `scripts/adicionar_hyperfree_qualitativos.py` | `qualitativo_patches.csv` | não reexecutado |

As tabelas originais foram geradas fora do Docker, com numpy 1.26.4
(registrado em `estatistica.json`); a imagem usa numpy 2.4.4, o que explica as
diferenças na 16ª casa decimal.

## Figuras usadas no texto

| Figura | Gerador |
|---|---|
| `figuras/{ap,gtc,boundaryiou}.pdf` (ilustração das métricas) | `figuras/gerar_ap_ar.py` (confere com `compute_ap_ar_fast.py`), `figuras/gerar_metricas.py` (confere com `figuras/four_metrics.py`) |
| `complementares/01_amostra_pastis`, `02_serie_temporal_mediana` | `figuras/complementares/scripts/gerar_figuras.py` |
| `complementares/ganhos_faixas*`, `ganhos_forest` | `scripts/parcelas/graficos_ganhos.py` |
| `complementares/blocos_espaciais`, `correlogramas_metricas` | `scripts/gerar_correlogramas.py` |
| `complementares/analise_fusoes*` | `scripts/gerar_analise_fusoes.py` |

`scripts/fontes_figuras.py` configura as fontes Latin Modern (exige uma
instalação TeX com `kpsewhich`). `scripts/renderizar_svg.py` converte SVG em PDF.

`figuras/complementares/scripts/gerar_figuras.py` e
`figuras/complementares/LEIA-ME.md` vêm de uma fase anterior do trabalho
(estudo de milho) e também geram figuras que não entram no texto final;
os caminhos `/workspace/pastis-refinement/...` que eles citam não fazem parte
deste repositório.

## Lacunas conhecidas

Estes itens do texto estão versionados, mas **o script que os gerou não foi
preservado**:

| Item | Observação |
|---|---|
| `tabelas/parcelas/ablacao_cascadepsp.tex`, `ablacao_segrefiner.tex`, `triagem_segrefiner.tex`, `ablacoes_por_patch.csv`, `ablacoes_resumo.csv` | Cabeçalho indica `scripts/parcelas/ablacoes.py`, que não existe mais. Dados de origem: campanhas de ablação listadas no [guia de reprodução](../reproducao/README.md#campanhas-usadas-no-tcc). |
| `tabelas/parcelas/correlograma.csv` | Sem gerador identificado. |
| `figuras/complementares/00_localizacao_pastis`, `03_mascaras_iniciais_parcelas`, `bandas_sentinel2_pastis`, `perdas_bce_edge`, `qualitativo_hrnet`, `qualitativo_neurofuser_cnn` | Geradas com Matplotlib em 27–29/11/2026, sem script salvo. Dados de apoio em `figuras/complementares/dados/`. |
| `figuras/revisao/*.pdf` | Diagramas da revisão bibliográfica (não dependem dos experimentos). |
