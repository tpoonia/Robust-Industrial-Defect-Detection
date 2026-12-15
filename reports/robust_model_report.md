# Model B — lighting-robust PatchCore

## Architecture and training method

Model B uses the same frozen ImageNet `ResNet50_Weights.IMAGENET1K_V2` layer 2/3 patch encoder, 256×256 input, 16×16 patch grid, 1,536-dimensional embeddings, nearest-neighbor anomaly maps, top-1%-mean image score, and fixed calibration protocol as Model A. It loads Model A's encoder weights and hash-checks the baseline checkpoint before fitting. Its bounded memory bank has 4,088 vectors: 2,048 clean and 2,040 augmentation-derived.

Only the official 178-image fit subset of `train/good` supplied features to the robust memory. The 31-image normal calibration subset was held out from both clean and augmented bank construction. Ten variants were generated for all 209 normal images (2,090 stored files), but only the 178×10 = **1,780** variants belonging to fit images were used for model fitting.

Variants: brightness reduction, low gamma, low contrast, soft shadow, uneven illumination, overexposure, underexposure, brightness+gamma, shadow+contrast, and exposure+brightness. Augmentation seed 2026 and severity 0.4 were recorded. These are synthetic photometric changes and preserve label and mask geometry.

## Execution and checkpoint

- Device: CPU; MPS was built but unavailable in this runtime.
- Model B total training/augmentation duration: **131.66 seconds**; augmentation materialization 73.72 seconds, feature fitting 57.36 seconds.
- Checkpoint: `models/robust/bottle/patchcore_bottle_robust.pt`.
- Config and calibration: `models/robust/bottle/config.json`, `calibration.json`, `experiments/configurations/robust_config.yaml`.
- Metadata: `experiments/results/robust_model_metadata.json`.
- Model B's baseline-checkpoint SHA-256 check passed; Model A was not modified. A backup was retained for a metadata-only correction to the robust checkpoint.

## Inference verification

`python scripts/verify_robust.py` passed on 3 real official test images and 4 conditions each (12 inference cases). All outputs were finite, maps were 1×1×256×256, and repeated scores/maps were reproducible.

## Measured evaluation

On the clean official test set, Model B image AUROC was **1.0000**, pixel AUROC **0.9847**, PRO@FPR≤0.30 **0.9536**, image precision **0.9844**, recall **1.0000**, and F1 **0.9921**. Mean CPU inference time was **19.60 ms/image**.

Under shadow lighting, Model B reached image AUROC **0.9571**, pixel AUROC **0.9759**, and PRO **0.9293**. Under combined lighting, image AUROC was **0.9952** and pixel AUROC **0.9819**. Full condition-specific results and confidence intervals are in `reports/controlled_experiment_report.md` and `experiments/results/robustness_comparison.json`.

These are measurements from one seeded run on the Bottle category; they do not establish universal factory robustness.
