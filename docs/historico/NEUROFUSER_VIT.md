# NeuroFuser Basic ViT — PASTIS123/4/5

Same experiment requested for the CNN, now with the unchanged public ViT implementation from NeuroFixer revision9462835bb69dae53423b2982de0bc9250c77e238. Input10-channel128×128 temporal median;3 classes;latent128,patch size8,four Transformer layers/four heads. Random initialization; no pretrained NeuroFuser weights.

Root: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/neurofuser_vit_123_4_5_20261115`.

Identical baseline configuration:100 epochs, Adam LR0.001, batch4, BF16, seed1, no augmentation/scheduler/early stopping. Folds1–3 train,4 validation,5 final test; train-only normalization; CE with void19 ignored. Select maximum validation binary parcel IoU. After all epochs, export only496 held-out fold5 patches with masks/classes/probabilities/provenance and audit exact coverage/checksums. This is one producer, not the complete5-fold OOF dataset.

Automatically refine using the same Cascade checkpoint as CNN: epoch2 SHA25627f31032b169bc92c1dfef82b7eccc903dde79146e1ff76d75e8eb4a1d2e100d, synthetic pretrained then80/20 real/strong synthetic, real HRNet/U-Net2D50/50, BCE+Edge. Cascade direct train123/val4. User explicitly accepts indirect dependency from existing producer OOF; do not claim fully independent outer-test refinement. No test-based selection or Cascade retraining.

Outputs and metrics mirror the CNN: `results.json`, `coarse/provenance_audit.json`, `report/{README.md,metrics.csv,metrics.png}`, `refinement/evaluation/{masks,probabilities,metrics.json,per_patch.json}`. Paired IoU,boundary IoU,precision,recall,AP50,AR50; own confidence primary, producer confidence auxiliary; altered/fixed/harmful pixel counts. Frozen source/config and exact resumable optimizer/RNG/selected checkpoints.

Run/resume:

```bash
docker exec -d -e TF_CPP_MIN_LOG_LEVEL=3 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 pastis-median-campaign /bin/bash -lc 'exec /opt/venv/bin/python -u /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/neurofuser_vit_123_4_5_20261115/code/scripts/run_neurofuser_vit.py run --root /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/neurofuser_vit_123_4_5_20261115 >> /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/neurofuser_vit_123_4_5_20261115/pipeline.log 2>&1'
```

Verify actual process and recent log writes before reporting liveness. Final success requires completion seal and audited results. No active agent polling during training.
