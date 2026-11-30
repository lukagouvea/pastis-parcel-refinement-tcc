# HyperFree-H SAMRefiner++ LoRA — cinco folds

| Produtor | Variante | IoU (%) | Δ coarse (p.p.) | Δ HyperFree congelado (p.p.) |
|---|---|---:|---:|---:|
| hrnet | frozen | 57.513 ± 1.044 | -13.986 ± 1.282 | 0.000 ± 0.000 |
| hrnet | coarse_rank | 65.996 ± 0.688 | -5.502 ± 0.634 | 8.484 ± 1.322 |
| hrnet | gt_rank | 62.595 ± 3.830 | -8.904 ± 3.702 | 5.082 ± 4.225 |
| unet2d | frozen | 57.029 ± 1.322 | -13.636 ± 1.306 | 0.000 ± 0.000 |
| unet2d | coarse_rank | 65.685 ± 0.479 | -4.980 ± 0.393 | 8.656 ± 1.175 |
| unet2d | gt_rank | 62.087 ± 3.885 | -8.578 ± 3.853 | 5.058 ± 4.412 |
| neurofuser_cnn | frozen | 57.130 ± 1.149 | -14.000 ± 1.236 | 0.000 ± 0.000 |
| neurofuser_cnn | coarse_rank | 65.717 ± 0.698 | -5.413 ± 0.555 | 8.587 ± 0.999 |
| neurofuser_cnn | gt_rank | 62.043 ± 3.832 | -9.087 ± 3.705 | 4.913 ± 4.328 |
