# Guia de reprodução

[Voltar ao README](../README.md)

## Campanhas usadas no TCC

Pasta-base: `experimentos/parcel_refinement_median_20261031/`.

| Etapa | Campanha | Ponto de entrada |
|---|---|---|
| Produtor HRNet + OCR (máscaras OOF) | `hrnet_median_oof_20261031` | `code/scripts/run_hrnet.py` |
| Produtor U-Net 2D (máscaras OOF) | `unet2d_median_oof_20261108` | `code/scripts/run_unet2d.py` |
| Produtor NeuroFuser CNN (Exp. II) | `neurofuser_cnn_123_4_5_20261115` (fold 1), `neurofuser_cnn_cross_validation_20261115` (folds 2–5) | `code/scripts/run_neurofuser_cnn.py`, `code/scripts/run_neurofuser_cv.py` |
| CascadePSP | `cascade_mixed_losses_20261111` (fold 1), `cascade_cross_validation_80_20_20261112` (folds 2–5) | fold 1: código de `cascade_hrnet_unet_oof80_strong20_20261110` (ver `experimentos/README.md`); folds 2–5: `code/scripts/run_cascade_cross_validation.py` |
| SegRefiner | `segrefiner_cross_validation_80_20_20261124` | `launch.sh {prepare\|verify\|run}` |
| SAMRefiner++ HyperFree-B (resultado principal) | `hyperfree_base_lora_cross_validation_20261129` | `launch.sh` |
| SAMRefiner++ HyperFree-H (ablação LoRA Base × Huge) | `hyperfree_lora_cross_validation_20261128` | `launch.sh` |
| Ablações do CascadePSP (fold 1) | `cascade_mixed_losses_20261111`, `cascade_preservation_unet_oof80_20261110`, `cascade_synthetic_real100_edge_20261112`, `cascade_upstream_oof80_edge_20261112` | ver `README.md` de cada campanha |
| Triagens curtas do SegRefiner | `segrefiner_texture_pilot_20261101`, `segrefiner_tanimoto_pilot_20261101`, `segrefiner_delineation_pilot_20261101` | ver `docs/historico/SEGREFINER_*_PILOT.md` |

As demais pastas em `experimentos/` são campanhas anteriores cujo código é
importado pelas campanhas acima (cada `code/` congelado pode carregar o `code/`
de outra campanha). Elas estão no repositório para que essa cadeia funcione.
O [índice de campanhas](../experimentos/README.md) detalha as dependências entre as cópias. A correspondência entre campanhas, folds e tabelas do texto está em
[`analise_tcc/tabelas/parcelas/fontes.json`](../analise_tcc/tabelas/parcelas/fontes.json).

## Reprodução

### 1. Requisitos

- GPU NVIDIA (experimentos numa RTX 5060, Blackwell sm_120, driver 580),
  Docker e NVIDIA Container Toolkit.
- Espaço: ~30 GB para o PASTIS, ~7 GB para pesos; as campanhas completas geram
  ~150 GB de saídas.

### 2. Ambiente

A imagem segue [dconsorte/pytorch-tensorflow-gpu](https://github.com/dconsorte/pytorch-tensorflow-gpu)
(Ubuntu 24.04, CUDA 12.8, Python 3.11, PyTorch nightly cu128, necessário para
Blackwell), com as versões fixadas a partir da imagem usada nos experimentos:

| Componente | Versão |
|---|---|
| Python | 3.11.15 |
| CUDA / cuDNN | 12.8 / 9.8 |
| torch / torchvision | 2.12.0.dev20260407+cu128 / 0.27.0.dev20260407+cu128 |
| numpy | 2.4.4 |

Lista completa: [`docker/pip-freeze-original.txt`](../docker/pip-freeze-original.txt).
Os scripts `launch.sh` das campanhas chamam a imagem pelo nome
`pytorch-tensorflow-gpu:latest`, então construa com essa tag:

```bash
docker build -t pytorch-tensorflow-gpu:latest -f docker/Dockerfile docker/
```

> **Wheels nightly saem do índice do PyTorch.** Em 2026-11-30 o torch
> `dev20260407` já não estava disponível; o mais próximo era o do dia seguinte:
> `--build-arg TORCH_VERSION=2.12.0.dev20260408+cu128`. Os resultados do TCC
> foram obtidos com `dev20260407`. O TensorFlow da imagem original foi omitido
> (não é usado).

### 3. Dados, pesos e layout

Execute os comandos a partir da raiz do repositório. Escolha caminhos absolutos no seu computador para a pasta de dados (`PASTIS_ROOT`) e para a pasta que contém a cópia do repositório e as dependências externas (`WORKSPACE`). Por exemplo, se a cópia se chama `pastis-parcel-refinement` e está em `~/projetos`:

```bash
export PASTIS_ROOT="$HOME/dados/pastis"
export WORKSPACE="$HOME/projetos"
```

O Docker monta `PASTIS_ROOT` em `/mnt/ssd1tb/pastis` e `WORKSPACE` em
`/workspace` dentro do contêiner. Esses destinos preservam os caminhos das
campanhas originais. Use o nome `pastis-parcel-refinement` para a cópia do
repositório dentro de `WORKSPACE`.

```
PASTIS_ROOT/
├── PASTIS/                                   # dataset oficial
├── checkpoints/
│   ├── segrefiner/segrefiner_lr_latest.pth
│   └── hyperfree/HyperFree-h.pth
└── experiments/parcel_refinement_median_20261031/   # cópias de experimentos/ (passo 4)

WORKSPACE/
├── pastis-parcel-refinement/                 # este repositório
├── CascadePSP/  SAMRefiner/                  # third_party/setup_third_party.sh
├── sam_vit_h_4b8939.pth  sam_vit_b_01ec64.pth
```

- **PASTIS**: [VSainteuf/pastis-benchmark](https://github.com/VSainteuf/pastis-benchmark).
- **Pesos pré-treinados** (baixar das fontes oficiais e conferir o SHA256):

| Arquivo | Destino | Fonte | SHA256 |
|---|---|---|---|
| `cascadepsp_pretrained.pth` | `WORKSPACE/CascadePSP/weights/` | [CascadePSP](https://github.com/hkchengrex/CascadePSP) | `fdfe793c9472c1e8209b834e8a63159498ee86a5a8d9bc4b09331a5e6e53276e` |
| `segrefiner_lr_latest.pth` | `$PASTIS_ROOT/checkpoints/segrefiner/` | [SegRefiner](https://github.com/MengyuWang826/SegRefiner) | `d5806a41a4bff6f1e313d1a9dcf18d11dab28e3a8e1497871a156214cd8fe07a` |
| `HyperFree-h.pth` | `$PASTIS_ROOT/checkpoints/hyperfree/` | [HyperFree](https://github.com/Jingtao-Li-CVer/HyperFree) | `587a70f7e8988f1d5d5f7e029a434cb2ef28186996e907fc0eb1efb4e78fe57c` |
| `HyperFree-b.pth` | `<campanha hyperfree_base_lora…>/checkpoints/` | [HyperFree](https://github.com/Jingtao-Li-CVer/HyperFree) | `bf207bf0d6a64e5a5e939cffbb850b0c72e29dda894ef9eda8950958688664c3` |
| `sam_vit_h_4b8939.pth` | `WORKSPACE/` | [segment-anything](https://github.com/facebookresearch/segment-anything#model-checkpoints) | `a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e` |
| `sam_vit_b_01ec64.pth` | `WORKSPACE/` | [segment-anything](https://github.com/facebookresearch/segment-anything#model-checkpoints) | `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912` |

### 4. Preparação

```bash
reproducao/preparar_layout.sh "$WORKSPACE"
```

O script clona CascadePSP e SAMRefiner nos commits usados (aplicando
`third_party/patches/`), copia as campanhas de `experimentos/` para
`$PASTIS_ROOT/experiments/` sem sobrescrever nada, cria o arquivo de
trava que o `launch.sh` do SegRefiner espera (`milho_final_20261124/campaign.lock`,
herdado de outra campanha que dividia a GPU) e confere os SHA256 dos pesos.
Se você já preparou as campanhas com uma versão anterior, atualize os três
`launch.sh` nas cópias sob `$PASTIS_ROOT/experiments/` com os do repositório.

### 5. Execução

Ordem: produtores (HRNet, U-Net 2D, NeuroFuser CNN) → CascadePSP → SegRefiner →
SAMRefiner++ HyperFree → análise. Para rodar os pontos de entrada em Python,
monte os dados com permissão de escrita. O exemplo abaixo mostra como abrir
a ajuda da campanha da HRNet com os caminhos do contêiner:

```bash
docker run --rm --gpus all --network none \
  --user "$(id -u):$(id -g)" --env HOME=/tmp \
  --mount "type=bind,src=$WORKSPACE,dst=/workspace,readonly" \
  --mount "type=bind,src=$PASTIS_ROOT,dst=/mnt/ssd1tb/pastis" \
  --workdir /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/hrnet_median_oof_20261031 \
  --entrypoint /opt/venv/bin/python pytorch-tensorflow-gpu:latest code/scripts/run_hrnet.py --help
```

Execute os `launch.sh` do SegRefiner e do HyperFree no host, a partir das
campanhas copiadas para `$PASTIS_ROOT/experiments/parcel_refinement_median_20261031/`.
Os lançadores usam as variáveis exportadas na etapa 3. Antes do modo `run`
do HyperFree-B, execute o modo `prepare` do HyperFree-H para criar o arquivo
de trava esperado pelo lançador do Base.
Detalhes de hiperparâmetros e protocolo: `config.json` e `README.md` de cada
campanha, e os diários em `docs/historico/`.

Testes (CPU, ~1 min; 305 testes passam em 2026-11-30):

```bash
docker run --rm --network none -v "$WORKSPACE":/workspace \
  --mount "type=bind,src=$PASTIS_ROOT,dst=/mnt/ssd1tb/pastis,readonly" \
  -w /workspace/pastis-parcel-refinement \
  --entrypoint /opt/venv/bin/python pytorch-tensorflow-gpu:latest -m pytest -q tests
```

`tests/test_synthetic_edge.py::test_coarses` aparece como erro de coleta: é uma
função auxiliar com prefixo `test_`, não um teste.

### 6. Tabelas e figuras do TCC

Ver [`analise_tcc/README.md`](../analise_tcc/README.md): qual script gera cada
tabela e figura do texto, ordem de execução e lacunas conhecidas. As tabelas, as figuras e as estatísticas por patch estão versionadas para consulta direta. O guia de análise registra as etapas verificadas e as lacunas conhecidas.


## Créditos

Este trabalho usa código e pesos dos projetos abaixo, que mantêm suas licenças.
Ao usar este repositório, cite também os trabalhos originais (referências em
[`CITATION.cff`](../CITATION.cff)).

| Método | Artigo | Código de referência |
|---|---|---|
| PASTIS / U-TAE | Sainte Fare Garnot e Landrieu, ICCV 2021 | [VSainteuf/pastis-benchmark](https://github.com/VSainteuf/pastis-benchmark) |
| HRNet + OCR¹ | Wang et al., TPAMI 2021; Yuan, Chen e Wang, ECCV 2020 | [HRNet/HRNet-Semantic-Segmentation](https://github.com/HRNet/HRNet-Semantic-Segmentation) |
| NeuroFuser / NeuroFixer | Erişen, 2026 | [serdarch/NeuroFixer](https://github.com/serdarch/NeuroFixer/tree/9462835bb69dae53423b2982de0bc9250c77e238) |
| CascadePSP | Cheng et al., CVPR 2020 | [hkchengrex/CascadePSP](https://github.com/hkchengrex/CascadePSP) (`481847c` + patch) |
| SegRefiner | Wang et al., NeurIPS 2023 | [MengyuWang826/SegRefiner](https://github.com/MengyuWang826/SegRefiner) |
| SAMRefiner | Lin et al., ICLR 2025 | [linyq2117/SAMRefiner](https://github.com/linyq2117/SAMRefiner) (`4bb7f95` + patch) |
| HyperFree | Li et al., CVPR 2025 | [Jingtao-Li-CVer/HyperFree](https://github.com/Jingtao-Li-CVer/HyperFree) |
| Segment Anything | Kirillov et al., ICCV 2023 | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) |

¹ A implementação usada está em
`experimentos/parcel_refinement_median_20261031/code/architecture.py`.

Código deste repositório: licença [MIT](../LICENSE).
