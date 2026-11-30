# NeuroFuser CNN — five-fold CV

Requested15/11/2026. Campaign `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/neurofuser_cnn_cross_validation_20261115`.

Reuse the completed original CNN experiment for split1(train123/val4/test5). Train four new independent CNN producers from random initialization,100 epochs each, on splits234/5/1,345/1/2,451/2/3,512/3/4. Preserve original latent128,10 median bands,3 classes,Adam0.001,batch4,BF16,seed1,no augmentation/scheduler/early stopping; train-only normalization and selection by validation binary parcel IoU.

Each producer exports only its held-out test fold. The same Cascade BCE+Edge80/20 trained for that official split refines its predictions; matching Cascade checkpoints are read from the completed Cascade CV, not selected by NeuroFuser test results. All models exclude their own test fold directly; the indirect dependency through existing producer OOF remains explicitly accepted by the user. This is not a fully independent outer-test refinement evaluation.

The parent controller freezes source/config/selection hashes, validates reused results read-only, executes remaining children sequentially in fresh processes, verifies completion and assembles a2433-patch global OOF dataset. Arrays link to original per-producer exports; global metadata preserves child producer source/metadata hashes while explicitly identifying the parent source provenance. Original experiment files are not rewritten.

Reports: `summary.json`, `metrics_mean_std.csv`, `metrics_per_fold.csv`, `README.md`; `visuals/tabela_medias.png` (means-only table), `tabela_folds.png`, `painel_completo.png`, `painel_ampliado.png`, `painel_extremos.png`, `painel_extremos_ampliado.png`, and six-page `paineis_e_metricas.pdf`. Mean±sampleSD(ddof1) across5folds, before/after and paired gains for IoU,boundary IoU,precision,recall,AP50,AR50. Auxiliary producer-confidence AP and pixel edit diagnostics are retained.

Random examples reuse the GT-only selections from the prior Cascade CV: one per geographic test fold. Best/worst examples are diagnostic posthoc choices byΔIoU among eligible patches, never used for checkpoint selection. Zoom48×48 maximizes changed valid pixels; displayed IoU refers to the whole patch. Artifact provenance/seals include input masks, source/code, patch metrics and output hashes. PDF embeds200dpi PNGs for consistent appearance.

Launch/resume:

```bash
docker exec -d -e TF_CPP_MIN_LOG_LEVEL=3 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 pastis-median-campaign /bin/bash -lc 'exec /opt/venv/bin/python -u /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/neurofuser_cnn_cross_validation_20261115/code/scripts/run_neurofuser_cv.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/neurofuser_cnn_cross_validation_20261115 >> /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/neurofuser_cnn_cross_validation_20261115/controller.log 2>&1'
```

Status: parent `status.json`, child `splits/split_N/status.json`, training `training/fold_N/progress.json`, logs `logs/split_N.log`. Confirm live process and log writes before asserting liveness. No active agent polling during training; the controller waits without model inference or token usage. Epoch checkpoints restore optimizer/RNG/sampler/history/selected weights on resumption. Never run two controllers or compete with an unrelated GPU job.
