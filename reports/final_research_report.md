# Robust Industrial Defect Detection Under Changing Lighting

**Project leads:** Tushar Poonia and Nandan N  
**Scope:** MVTec AD Bottle, one seeded CPU training run, controlled photometric robustness evaluation.

## 1. Abstract

This project evaluates whether adding lighting-augmented normal features to a PatchCore-style anomaly memory improves industrial defect detection under illumination shifts. The study uses the official MVTec AD Bottle category, fits a clean baseline and a lighting-robust variant with the same pretrained ResNet-50 V2 feature encoder, and evaluates both on identical official test images under twelve conditions. Both models reached image AUROC 1.0000 on clean inputs. Under synthetic shadow, image AUROC was 0.7040 for Model A and 0.9571 for Model B; under a combined lighting transform it was 0.9333 and 0.9952 respectively. Clean pixel AUROC was 0.9849 and 0.9847. These measurements indicate strong gains for the tested shadow and combined conditions, with small regressions in some other shifts. They do not establish universal industrial robustness.

## 2. Introduction

Industrial visual inspection must distinguish normal products from defects despite changes in illumination. Brightness, exposure, shadows, and spatially uneven light can alter an image even when the product itself is unchanged. A detector that responds to lighting variation may create false alarms or miss defects. This study evaluates a normal-only anomaly detection approach on a standard industrial benchmark and tests whether a memory bank enriched with photometric variants changes that behavior.

## 3. Research problem

The research question is: **How does lighting augmentation affect industrial anomaly detection under controlled illumination shifts?** Specifically, the experiment compares image classification and pixel localization performance for a clean normal patch memory and a lighting-enriched normal patch memory when both receive the same held-out test inputs.

## 4. Motivation

MVTec AD provides defect-free training data, defective and defect-free test examples, and pixel-precise masks. Its normal-only split supports anomaly detection without training on defect labels. Controlled photometric transformations provide repeatable stress conditions while keeping defect geometry and ground-truth masks aligned.

## 5. Research objectives

- Validate the official Bottle files, readability, dimensions, and image/mask pairing.
- Fit two comparable models using only official normal training data.
- Calibrate operational thresholds without using test labels.
- Compare both models on identical original and transformed test images.
- Measure image detection, pixel localization, PRO, thresholded metrics, uncertainty, and CPU inference time.
- Provide real-image localization panels, an interactive inspection dashboard, and a rendered MP4 based on measured outputs.

## 6. Related methodology

PatchCore uses pretrained convolutional features from normal images and nearest-neighbor distances to identify anomalous patches (Roth et al., CVPR 2022). MVTec AD was introduced as a real-world unsupervised anomaly detection benchmark with image-level labels and pixel annotations (Bergmann et al., CVPR 2019). This implementation is a compute-bounded PatchCore-style variant: its memory coreset uses deterministic random sampling rather than canonical greedy k-center selection. MVTec is an anomaly detection benchmark, so bounding-box mAP is not applicable.

## 7. Dataset description

The official Bottle category is at `data/raw/mvtec_ad/bottle/`.

| Split/category | Images |
|---|---:|
| Train / good | 209 |
| Test / good | 20 |
| Test / broken_large | 20 |
| Test / broken_small | 22 |
| Test / contamination | 21 |
| Defect masks | 63 |

All 292 images and all 63 masks are readable at 900×900. Dataset validation passes. Training uses `train/good` only; official test images and masks are reserved for evaluation. Transformed inputs are ephemeral evaluation copies; source data is unchanged.

## 8. System architecture

The pipeline is shown in `visualization/architecture/architecture.mmd`. A frozen pretrained ResNet-50 extracts layer 2 and layer 3 features. The fused 1,536-channel feature map is pooled to a 16×16 grid for 256×256 inputs. A bounded nearest-neighbor patch memory produces pixel anomaly maps. The image score is the mean of the highest-scoring 1% of map pixels. Model A uses clean normal features; Model B uses a balanced mixture of clean and lighting-variant normal features. Thresholds are calibrated on held-out normal training images, then frozen for official test evaluation.

## 9. Model A methodology

Model A uses torchvision `ResNet50_Weights.IMAGENET1K_V2`, frozen during fitting. The fixed seed 42 split 209 normal images into 178 memory-fit images and 31 calibration images. The memory bank contains 4,096 randomly selected patch vectors of dimension 1,536. Image and pixel thresholds are the 99th percentile of calibration image scores and 99.5th percentile of calibration normal pixel scores. The checkpoint is `models/baseline/bottle/patchcore_bottle.pt`.

## 10. Model B methodology

Model B reuses Model A's encoder and the same fit/calibration split. Its memory contains 2,048 clean vectors and 2,040 augmented vectors (4,088 total). The robust checkpoint is `models/robust/bottle/patchcore_bottle_robust.pt`. Baseline hash verification passed before and after Model B construction.

## 11. Lighting augmentation methodology

Ten fixed-seed variants at severity 0.4 were used: brightness down, low gamma, low contrast, soft shadow, uneven illumination, overexposure, underexposure, brightness plus gamma, shadow plus contrast, and exposure plus brightness. The generator materialized 2,090 files from all 209 normal images; the 1,780 variants from the 178 memory-fit images were used for Model B fitting. Variants from calibration images were not used in either model's memory. All transformations are photometric and preserve spatial alignment.

## 12. Experimental setup

The environment was Python 3.12.15 arm64 with PyTorch 2.15.0 and torchvision 0.29.2. A real checkpoint preflight verified the official weight file's full SHA-256 (`11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`) and extracted finite `[1,1536,16,16]` features from a real training image. MPS was built but unavailable at runtime, so training and evaluation used CPU. Model A fitting/calibration took 6.60 seconds. Model B generation took 73.72 seconds, feature fitting 57.36 seconds, and total recorded duration 131.66 seconds.

Both models were evaluated on the same 83 official test images under clean lighting and eleven deterministic shifts: three levels of brightness reduction, increased brightness, overexposure, underexposure, gamma variation, reduced contrast, shadow, uneven illumination, and combined lighting. Seed 310 controlled test transformations and the stratified image bootstrap. Timings measure model inference only, excluding image loading and preprocessing.

## 13. Evaluation metrics

- Image AUROC and fixed-threshold accuracy, precision, recall, and F1.
- Pixel AUROC and PRO integrated to FPR 0.30, plus fixed-threshold pixel precision, recall, and F1.
- Stratified bootstrap 95% intervals for image AUROC using 300 resamples.
- Mean inference milliseconds per image for each model/condition.

Each model's image and pixel threshold came from its own held-out normal calibration data. Test labels were never used for threshold selection. PRO is computed by averaging overlap across connected ground-truth regions and integrating the sampled curve up to 0.30 FPR. mAP is not reported because there are no bounding-box annotations.

## 14. Experimental results

### Clean condition

| Metric | Model A | Model B |
|---|---:|---:|
| Image AUROC | 1.0000 | 1.0000 |
| Image accuracy | 1.0000 | 0.9880 |
| Image precision / recall / F1 | 1.0000 / 1.0000 / 1.0000 | 0.9844 / 1.0000 / 0.9921 |
| Pixel AUROC | 0.9849 | 0.9847 |
| PRO@FPR≤0.30 | 0.9541 | 0.9536 |
| Pixel precision / recall / F1 | 0.4550 / 0.9805 / 0.6216 | 0.4378 / 0.9842 / 0.6061 |
| Mean CPU inference | 19.77 ms/image | 19.60 ms/image |

### Image AUROC by condition

| Condition | Model A | Model B | B − A |
|---|---:|---:|---:|
| Clean | 1.0000 | 1.0000 | +0.0000 |
| Brightness −10% | 1.0000 | 1.0000 | +0.0000 |
| Brightness −25% | 1.0000 | 1.0000 | +0.0000 |
| Brightness −50% | 1.0000 | 0.9992 | −0.0008 |
| Brightness increase | 1.0000 | 1.0000 | +0.0000 |
| Overexposure | 1.0000 | 1.0000 | +0.0000 |
| Underexposure | 1.0000 | 0.9992 | −0.0008 |
| Gamma variation | 1.0000 | 1.0000 | +0.0000 |
| Reduced contrast | 1.0000 | 0.9992 | −0.0008 |
| Shadow | 0.7040 | 0.9571 | +0.2532 |
| Uneven illumination | 1.0000 | 1.0000 | +0.0000 |
| Combined | 0.9333 | 0.9952 | +0.0619 |

Full image/pixel precision, recall, F1, AUROC intervals, PRO, confusion matrices, and timing are in `reports/controlled_experiment_report.md` and `experiments/results/robustness_comparison.json`.

## 15. Comparative analysis

Lighting augmentation produced large image AUROC gains for the tested shadow condition (+0.2532) and combined condition (+0.0619). It preserved clean image AUROC at 1.0000, while clean pixel AUROC was 0.0002 lower. Model B had slight image AUROC regressions under 50% brightness reduction, underexposure, and reduced contrast. Its image F1 under shadow equals Model A's despite a higher AUROC because the fixed thresholds still flag some shadowed normal images; this distinction is reflected in the confusion matrices. CPU inference latency was approximately 19–20 ms/image for both models. The evidence supports condition-specific robustness, not a blanket improvement.

## 16. Visualization results

- Baseline ROC and confusion plots: `visualization/graphs/baseline_roc.png`, `baseline_confusion_matrix.png`.
- Baseline 15-example heatmap gallery and normal/defect panel: `visualization/graphs/baseline_heatmap_gallery.png`, `baseline_normal_vs_defective.png`.
- Per-condition Model B heatmaps: `visualization/robust_heatmaps/`.
- Paired Model A/B localization panels for the same six images under clean, shadow, and combined lighting: `visualization/comparisons/localization_clean.png`, `localization_shadow.png`, `localization_combined.png`.
- Comparative metric and confusion plots: `visualization/graphs/robustness_model_comparison.png`, `robustness_confusion_matrices.png`.

The paired panels use shared heatmap scaling within each condition and show original input, transformed input, official mask, both model heatmaps, overlays, scores, thresholds, and predictions.

## 17. Discussion

The baseline detects Bottle anomalies very well under the original test lighting, but its image ranking degrades under shadow. Adding shadow/illumination examples to the normal memory substantially improves the shadow ranking and improves the combined shift. As expected for a single category and one seeded run, the result is not uniform across conditions. Pixel precision is lower than pixel recall at the fixed normal-derived operating point, so localization maps are sensitive and may cover extra normal pixels. The normal-only quantile calibration was kept fixed to avoid optimistic test-specific threshold tuning.

## 18. Limitations

- Evaluation covers one object category and one official test split.
- The run uses a single training seed; bootstrap intervals represent resampling of test images, not variation across trained seeds or production environments.
- The memory coreset uses random selection rather than canonical greedy k-center.
- Photometric transforms approximate, but do not reproduce, camera response, color temperature, material reflection, physical occlusion, and geometry-dependent shadows.
- MPS was unavailable; measured timing is for CPU in this runtime.
- Synthetic conveyor motion is a visual simulation. Test images and predictions in the dashboard are genuine; factory graphics do not model a physical line.
- The dashboard passed in-process interaction tests, but this sandbox disallows local socket binding, so browser launch was not verified here.

## 19. Future work

Repeat training with multiple seeds and additional MVTec categories; compare greedy coreset selection; include measured real illumination variation and camera changes; assess calibration under class imbalance; optimize CPU/MPS throughput; and evaluate on a separately collected production dataset before operational use.

## 20. Conclusion

The validated Bottle experiment shows that the lighting-augmented PatchCore memory improved image and pixel AUROC under synthetic shadows and combined illumination while leaving clean image AUROC unchanged. Small regressions appeared in several other shifts, and clean pixel F1 was slightly lower. Results are reproducible from the saved configs, checkpoints, dataset, and scripts, but conclusions should remain limited to this benchmark category and run.

## 21. References

1. P. Bergmann et al., “MVTec AD—A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,” *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2019.
2. K. Roth et al., “Towards Total Recall in Industrial Anomaly Detection,” *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2022.
3. Torchvision, `ResNet50_Weights.IMAGENET1K_V2` model and pretrained-weight interface, https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html.

No fabricated metric, sample, prediction, or citation is used in this report.


## Lighting-aware threshold calibration (added 2026-12-14)

The original operating points were the 99th percentile of anomaly scores on 31 clean, held-out normal images. Under shadow this made **both** models reject all 20 good test bottles, despite Model B's image AUROC of 0.957 (vs 0.704). `scripts/calibrate_lighting_thresholds.py` recalibrates on the **same 31 held-out normal training images**, scored clean and under the 10 training-time lighting variants (341 normal scores per model; no test images, conditions or severities used). The clean thresholds were reproduced exactly before recalibration, and all 24 stored image AUROCs were reproduced before metrics were computed. Checkpoints are unchanged; the new thresholds are in `models/*/bottle/calibration_lighting.json`.

| Configuration (12 conditions, 996 decisions) | Threshold | False alarms /240 | Missed /756 | Worst-condition balanced acc. |
|---|---|---|---|---|
| A · clean threshold | 20.41 | 27 | 0 | 0.500 |
| A · lighting-aware | 35.81 | 0 | 672 | 0.532 |
| B · clean threshold | 20.18 | 33 | 0 | 0.500 |
| **B · lighting-aware** | **27.92** | **0** | **118** | **0.921** |

Shadow, Model B: 20/20 false alarms → 0/20, with 10/63 defects missed (9 of them contamination). The 2×2 shows that the augmented memory bank and the lighting-aware threshold are complementary: recalibrating Model A the same way destroys its recall, because its normal scores are not stable under lighting. Remaining cost: about 16% of defects missed, concentrated in subtle contamination. Full details: `reports/threshold_calibration_report.md`, `experiments/results/threshold_calibration_comparison.json`, `visualization/graphs/threshold_calibration_comparison.png`.
