# NeuroFuser Basic CNN — PASTIS123/4/5

Requested15/11/2026. Public NeuroFixer revision `9462835bb69dae53423b2982de0bc9250c77e238`, native demo CNN encoder and decoder, latent128,10 input bands,3 classes,1,623,853 parameters. No pretrained NeuroFuser weights.

Production root: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/neurofuser_cnn_123_4_5_20261115`.

Training uses only the existing temporal-median images and targets. Folds1–3 train,4 validation,5 final test. Same producer baseline as U-Net2D:100 epochs, Adam LR0.001, batch4, BF16, seed1, no augmentation/scheduler/early stopping. Normalization uses training patches only. CE ignores void19 and distinguishes background0/interior1/margin2. Selection maximizes binary interior validation IoU. Test is exported only after training ends, using the selected weights. Only the496 fold5 patches are exported; this is one producer, not a complete five-fold OOF dataset.

Frozen config, input manifest/data hashes and source hashes are verified. Resumable checkpoints include Adam, RNG, sampler, history and best weights. Test exports contain binary masks (`argmax3==1`),3-class maps, FP32 probabilities and metadata identifying producer/splits/checkpoint and artifact hashes.

The automatic postprocessing stage uses the fixed Cascade from `cascade_mixed_losses_20261111/cases/bce_edge/training/best_model.pth`, epoch2, SHA256 `27f31032b169bc92c1dfef82b7eccc903dde79146e1ff76d75e8eb4a1d2e100d`. Synthetic pretrained initialization, then80% real/20% strong synthetic, real HRNet/U-Net2D50/50, BCE+Edge. Direct training folds1–3, validation4; fold5 excluded directly. Existing producer OOF introduces an indirect test dependency explicitly accepted by the user on15/11/2026. Do not describe this refinement as a fully independent outer-test evaluation. No Cascade retraining/retuning and no test-based selection.

Outputs: `test/fold_1/metrics.json`, `coarse/provenance_audit.json`, `refinement/evaluation/{masks,probabilities,metrics.json,per_patch.json}`, `results.json`, `report/{README.md,metrics.csv,metrics.png}`. Report includes IoU, boundary IoU, precision, recall, AP50, AR50, producer-confidence auxiliary AP and counts of changed/fixed/harmful pixels. This single split has no mean±SD across folds.

Run/resume via the frozen runner:

```bash
docker exec -d -e TF_CPP_MIN_LOG_LEVEL=3 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 pastis-median-campaign /bin/bash -lc 'exec /opt/venv/bin/python -u /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/neurofuser_cnn_123_4_5_20261115/code/scripts/run_neurofuser_cnn.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/neurofuser_cnn_123_4_5_20261115 >> /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/neurofuser_cnn_123_4_5_20261115/pipeline.log 2>&1'
```

Do not infer liveness from statusJSON alone: check the actual container/process and log modification time. Completion requires `completion.json`, audited exports and final results. No continuous agent monitoring is required.
