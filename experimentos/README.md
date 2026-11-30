# Campanhas experimentais

Cada pasta em `parcel_refinement_median_20261031/` é uma campanha. Dela foram
versionados o código congelado (`code/`, exatamente o que foi executado) e os
metadados de topo (`config.json`, `README.md`, proveniência, métricas
agregadas, `launch.sh`). Saídas de execução, máscaras, checkpoints e métricas por
patch ficam fora do git.

O código congelado de uma campanha pode importar o de outra. Por isso, além das
campanhas citadas no TCC, estão aqui também as campanhas das quais elas
dependem. Para executar, copie esta pasta para
`/mnt/ssd1tb/pastis/experiments/` (`reproducao/preparar_layout.sh` faz isso).

## Campanhas citadas no TCC

| Papel no texto | Campanha |
|---|---|
| Produtor HRNet + OCR | `hrnet_median_oof_20261031` |
| Produtor U-Net 2D | `unet2d_median_oof_20261108` |
| Produtor NeuroFuser CNN (Experimento II) | `neurofuser_cnn_123_4_5_20261115`, `neurofuser_cnn_cross_validation_20261115` |
| CascadePSP | `cascade_mixed_losses_20261111` (fold 1), `cascade_cross_validation_80_20_20261112` (folds 2–5) |
| SegRefiner | `segrefiner_cross_validation_80_20_20261124` |
| SAMRefiner++ HyperFree-B (principal) | `hyperfree_base_lora_cross_validation_20261129` |
| SAMRefiner++ HyperFree-H (ablação) | `hyperfree_lora_cross_validation_20261128` |
| Ablações do CascadePSP | `cascade_mixed_losses_20261111`, `cascade_preservation_unet_oof80_20261110`, `cascade_synthetic_real100_edge_20261112`, `cascade_upstream_oof80_edge_20261112` |
| Triagens do SegRefiner | `segrefiner_texture_pilot_20261101`, `segrefiner_tanimoto_pilot_20261101`, `segrefiner_delineation_pilot_20261101` |

## Dependências de código

`code/` (raiz, com `architecture.py` da HRNet + OCR), `preflight`,
`delineation_pilot_preflight_20261101`, `cascadepsp_losses_20261101`,
`cascade_losses_ap_ar_20261102`, `cascade_losses_ap_ar_fresh_20261102`,
`cascade_synthetic_counts_20261104`, `cascade_agnostic_v2_60_20261109`,
`cascade_hrnet_unet_oof80_strong20_20261110`, `segrefiner_median_split123_4_5_20261031`,
`segrefiner_spectral_pilot_20261102`, `segrefiner_synthetic_oof_20261103`,
`segrefiner_synthetic_search_20261104`, `segrefiner_agnostic_v2_60_20261107`,
`segrefiner_v2_hrnet_fold5_20261108`, `segrefiner_v2_unet2d_fold5_20261108`,
`unet_oof80_strong20_refiners_20261109`, `segrefiner_hrnet_unet_oof80_edge_20261113`,
`samrefiner_hrnet_unet_cv_20261113`, `samrefiner_iou_lora_123_4_5_20261116`,
`samrefiner_lora_cross_validation_20261116`, `samrefiner_neurofuser_cnn_cv_20261116`.

Campanhas sem `code/` próprio usaram o código de outra campanha, registrado na
sua proveniência:

| Campanha | Código usado (segundo `source_provenance.json` / `config.json`) |
|---|---|
| `cascade_mixed_losses_20261111` | `cascade_hrnet_unet_oof80_strong20_20261110` |
| `samrefiner_neurofuser_cnn_cv_20261116` | `samrefiner_hrnet_unet_cv_20261113` |
| `segrefiner_synthetic_oof_20261103` | código do projeto na época (não congelado) |
