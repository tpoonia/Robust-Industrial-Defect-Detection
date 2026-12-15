# Controlled lighting robustness experiment

## Method

Both checkpoints were evaluated on the same 83 official MVTec Bottle test files under clean lighting and deterministic photometric transforms. Every condition used the same transformed files for both models, and masks were unchanged spatially. Image and pixel thresholds were calibrated on held-out normal training images and held fixed; test labels were not used for threshold selection. Reported time is mean model inference milliseconds per image on CPU; preprocessing and image file I/O are excluded.

## Image-level detection

| Condition | Metric | Model A | Model B | B − A |
|---|---|---:|---:|---:|
| clean | image_auroc | 1.0000 | 1.0000 | +0.0000 |
| clean | image_accuracy | 1.0000 | 0.9880 | -0.0120 |
| clean | image_precision | 1.0000 | 0.9844 | -0.0156 |
| clean | image_recall | 1.0000 | 1.0000 | +0.0000 |
| clean | image_f1 | 1.0000 | 0.9921 | -0.0079 |
| brightness_10 | image_auroc | 1.0000 | 1.0000 | +0.0000 |
| brightness_10 | image_accuracy | 1.0000 | 0.9880 | -0.0120 |
| brightness_10 | image_precision | 1.0000 | 0.9844 | -0.0156 |
| brightness_10 | image_recall | 1.0000 | 1.0000 | +0.0000 |
| brightness_10 | image_f1 | 1.0000 | 0.9921 | -0.0079 |
| brightness_25 | image_auroc | 1.0000 | 1.0000 | +0.0000 |
| brightness_25 | image_accuracy | 1.0000 | 0.9880 | -0.0120 |
| brightness_25 | image_precision | 1.0000 | 0.9844 | -0.0156 |
| brightness_25 | image_recall | 1.0000 | 1.0000 | +0.0000 |
| brightness_25 | image_f1 | 1.0000 | 0.9921 | -0.0079 |
| brightness_50 | image_auroc | 1.0000 | 0.9992 | -0.0008 |
| brightness_50 | image_accuracy | 0.9880 | 0.9880 | +0.0000 |
| brightness_50 | image_precision | 0.9844 | 0.9844 | +0.0000 |
| brightness_50 | image_recall | 1.0000 | 1.0000 | +0.0000 |
| brightness_50 | image_f1 | 0.9921 | 0.9921 | +0.0000 |
| brightness_up | image_auroc | 1.0000 | 1.0000 | +0.0000 |
| brightness_up | image_accuracy | 0.9880 | 0.9880 | +0.0000 |
| brightness_up | image_precision | 0.9844 | 0.9844 | +0.0000 |
| brightness_up | image_recall | 1.0000 | 1.0000 | +0.0000 |
| brightness_up | image_f1 | 0.9921 | 0.9921 | +0.0000 |
| overexposure | image_auroc | 1.0000 | 1.0000 | +0.0000 |
| overexposure | image_accuracy | 0.9880 | 0.9880 | +0.0000 |
| overexposure | image_precision | 0.9844 | 0.9844 | +0.0000 |
| overexposure | image_recall | 1.0000 | 1.0000 | +0.0000 |
| overexposure | image_f1 | 0.9921 | 0.9921 | +0.0000 |
| underexposure | image_auroc | 1.0000 | 0.9992 | -0.0008 |
| underexposure | image_accuracy | 0.9880 | 0.9880 | +0.0000 |
| underexposure | image_precision | 0.9844 | 0.9844 | +0.0000 |
| underexposure | image_recall | 1.0000 | 1.0000 | +0.0000 |
| underexposure | image_f1 | 0.9921 | 0.9921 | +0.0000 |
| gamma_variation | image_auroc | 1.0000 | 1.0000 | +0.0000 |
| gamma_variation | image_accuracy | 1.0000 | 0.9880 | -0.0120 |
| gamma_variation | image_precision | 1.0000 | 0.9844 | -0.0156 |
| gamma_variation | image_recall | 1.0000 | 1.0000 | +0.0000 |
| gamma_variation | image_f1 | 1.0000 | 0.9921 | -0.0079 |
| contrast_low | image_auroc | 1.0000 | 0.9992 | -0.0008 |
| contrast_low | image_accuracy | 1.0000 | 0.9880 | -0.0120 |
| contrast_low | image_precision | 1.0000 | 0.9844 | -0.0156 |
| contrast_low | image_recall | 1.0000 | 1.0000 | +0.0000 |
| contrast_low | image_f1 | 1.0000 | 0.9921 | -0.0079 |
| shadow | image_auroc | 0.7040 | 0.9571 | +0.2532 |
| shadow | image_accuracy | 0.7590 | 0.7590 | +0.0000 |
| shadow | image_precision | 0.7590 | 0.7590 | +0.0000 |
| shadow | image_recall | 1.0000 | 1.0000 | +0.0000 |
| shadow | image_f1 | 0.8630 | 0.8630 | +0.0000 |
| uneven_illumination | image_auroc | 1.0000 | 1.0000 | +0.0000 |
| uneven_illumination | image_accuracy | 1.0000 | 0.9880 | -0.0120 |
| uneven_illumination | image_precision | 1.0000 | 0.9844 | -0.0156 |
| uneven_illumination | image_recall | 1.0000 | 1.0000 | +0.0000 |
| uneven_illumination | image_f1 | 1.0000 | 0.9921 | -0.0079 |
| combined | image_auroc | 0.9333 | 0.9952 | +0.0619 |
| combined | image_accuracy | 0.9639 | 0.9639 | +0.0000 |
| combined | image_precision | 0.9545 | 0.9545 | +0.0000 |
| combined | image_recall | 1.0000 | 1.0000 | +0.0000 |
| combined | image_f1 | 0.9767 | 0.9767 | +0.0000 |

## Pixel-level localization

| Condition | Metric | Model A | Model B | B − A |
|---|---|---:|---:|---:|
| clean | pixel_auroc | 0.9849 | 0.9847 | -0.0002 |
| clean | pixel_pro_auc_fpr_0_30 | 0.9541 | 0.9536 | -0.0005 |
| clean | pixel_precision | 0.4550 | 0.4378 | -0.0172 |
| clean | pixel_recall | 0.9805 | 0.9842 | +0.0037 |
| clean | pixel_f1 | 0.6216 | 0.6061 | -0.0155 |
| brightness_10 | pixel_auroc | 0.9849 | 0.9845 | -0.0004 |
| brightness_10 | pixel_pro_auc_fpr_0_30 | 0.9535 | 0.9527 | -0.0008 |
| brightness_10 | pixel_precision | 0.4538 | 0.4393 | -0.0145 |
| brightness_10 | pixel_recall | 0.9791 | 0.9817 | +0.0026 |
| brightness_10 | pixel_f1 | 0.6202 | 0.6070 | -0.0132 |
| brightness_25 | pixel_auroc | 0.9847 | 0.9843 | -0.0004 |
| brightness_25 | pixel_pro_auc_fpr_0_30 | 0.9533 | 0.9525 | -0.0008 |
| brightness_25 | pixel_precision | 0.4507 | 0.4399 | -0.0108 |
| brightness_25 | pixel_recall | 0.9772 | 0.9783 | +0.0011 |
| brightness_25 | pixel_f1 | 0.6169 | 0.6069 | -0.0100 |
| brightness_50 | pixel_auroc | 0.9840 | 0.9837 | -0.0003 |
| brightness_50 | pixel_pro_auc_fpr_0_30 | 0.9514 | 0.9507 | -0.0007 |
| brightness_50 | pixel_precision | 0.4299 | 0.4297 | -0.0003 |
| brightness_50 | pixel_recall | 0.9767 | 0.9773 | +0.0006 |
| brightness_50 | pixel_f1 | 0.5971 | 0.5969 | -0.0002 |
| brightness_up | pixel_auroc | 0.9849 | 0.9846 | -0.0003 |
| brightness_up | pixel_pro_auc_fpr_0_30 | 0.9539 | 0.9538 | -0.0000 |
| brightness_up | pixel_precision | 0.4380 | 0.4199 | -0.0182 |
| brightness_up | pixel_recall | 0.9840 | 0.9866 | +0.0026 |
| brightness_up | pixel_f1 | 0.6062 | 0.5891 | -0.0171 |
| overexposure | pixel_auroc | 0.9849 | 0.9846 | -0.0003 |
| overexposure | pixel_pro_auc_fpr_0_30 | 0.9540 | 0.9542 | +0.0002 |
| overexposure | pixel_precision | 0.3979 | 0.3833 | -0.0147 |
| overexposure | pixel_recall | 0.9889 | 0.9899 | +0.0010 |
| overexposure | pixel_f1 | 0.5675 | 0.5526 | -0.0149 |
| underexposure | pixel_auroc | 0.9844 | 0.9840 | -0.0004 |
| underexposure | pixel_pro_auc_fpr_0_30 | 0.9522 | 0.9513 | -0.0008 |
| underexposure | pixel_precision | 0.4436 | 0.4374 | -0.0062 |
| underexposure | pixel_recall | 0.9770 | 0.9773 | +0.0003 |
| underexposure | pixel_f1 | 0.6101 | 0.6043 | -0.0058 |
| gamma_variation | pixel_auroc | 0.9842 | 0.9841 | -0.0001 |
| gamma_variation | pixel_pro_auc_fpr_0_30 | 0.9533 | 0.9530 | -0.0002 |
| gamma_variation | pixel_precision | 0.4408 | 0.4249 | -0.0160 |
| gamma_variation | pixel_recall | 0.9807 | 0.9829 | +0.0022 |
| gamma_variation | pixel_f1 | 0.6082 | 0.5933 | -0.0150 |
| contrast_low | pixel_auroc | 0.9847 | 0.9843 | -0.0004 |
| contrast_low | pixel_pro_auc_fpr_0_30 | 0.9533 | 0.9528 | -0.0005 |
| contrast_low | pixel_precision | 0.4535 | 0.4406 | -0.0129 |
| contrast_low | pixel_recall | 0.9762 | 0.9783 | +0.0021 |
| contrast_low | pixel_f1 | 0.6193 | 0.6075 | -0.0117 |
| shadow | pixel_auroc | 0.9473 | 0.9759 | +0.0286 |
| shadow | pixel_pro_auc_fpr_0_30 | 0.8362 | 0.9293 | +0.0931 |
| shadow | pixel_precision | 0.2274 | 0.2831 | +0.0557 |
| shadow | pixel_recall | 0.9837 | 0.9840 | +0.0003 |
| shadow | pixel_f1 | 0.3694 | 0.4396 | +0.0703 |
| uneven_illumination | pixel_auroc | 0.9851 | 0.9848 | -0.0003 |
| uneven_illumination | pixel_pro_auc_fpr_0_30 | 0.9544 | 0.9538 | -0.0006 |
| uneven_illumination | pixel_precision | 0.4523 | 0.4359 | -0.0164 |
| uneven_illumination | pixel_recall | 0.9822 | 0.9847 | +0.0024 |
| uneven_illumination | pixel_f1 | 0.6194 | 0.6043 | -0.0151 |
| combined | pixel_auroc | 0.9765 | 0.9819 | +0.0053 |
| combined | pixel_pro_auc_fpr_0_30 | 0.9260 | 0.9450 | +0.0189 |
| combined | pixel_precision | 0.3665 | 0.3746 | +0.0082 |
| combined | pixel_recall | 0.9825 | 0.9814 | -0.0011 |
| combined | pixel_f1 | 0.5338 | 0.5423 | +0.0084 |

## Image AUROC 95% bootstrap intervals

| Condition | Model A interval | Model B interval |
|---|---:|---:|
| clean | [1.0000, 1.0000] | [1.0000, 1.0000] |
| brightness_10 | [1.0000, 1.0000] | [1.0000, 1.0000] |
| brightness_25 | [1.0000, 1.0000] | [1.0000, 1.0000] |
| brightness_50 | [1.0000, 1.0000] | [0.9952, 1.0000] |
| brightness_up | [1.0000, 1.0000] | [1.0000, 1.0000] |
| overexposure | [1.0000, 1.0000] | [1.0000, 1.0000] |
| underexposure | [1.0000, 1.0000] | [0.9952, 1.0000] |
| gamma_variation | [1.0000, 1.0000] | [1.0000, 1.0000] |
| contrast_low | [1.0000, 1.0000] | [0.9952, 1.0000] |
| shadow | [0.5710, 0.8290] | [0.9163, 0.9913] |
| uneven_illumination | [1.0000, 1.0000] | [1.0000, 1.0000] |
| combined | [0.8484, 1.0000] | [0.9841, 1.0000] |

## Inference time

| Condition | Model A ms/image | Model B ms/image |
|---|---:|---:|
| clean | 19.77 | 19.60 |
| brightness_10 | 19.64 | 19.40 |
| brightness_25 | 19.37 | 19.36 |
| brightness_50 | 19.35 | 19.36 |
| brightness_up | 19.44 | 19.41 |
| overexposure | 19.34 | 19.42 |
| underexposure | 19.32 | 19.44 |
| gamma_variation | 19.86 | 19.85 |
| contrast_low | 19.46 | 19.33 |
| shadow | 19.22 | 19.18 |
| uneven_illumination | 19.44 | 19.42 |
| combined | 19.47 | 19.44 |

## Measured interpretation

- Clean image AUROC was 1.0000 for Model A and 1.0000 for Model B; Model B’s clean pixel AUROC change was -0.0002.
- Under shadows, image AUROC changed from 0.7040 to 0.9571 (B − A +0.2532); pixel AUROC changed from 0.9473 to 0.9759.
- Under combined lighting, image AUROC changed from 0.9333 to 0.9952 (B − A +0.0619).
- Results are condition-specific. The measured gains under shadow and combined lighting do not imply a universal robustness improvement; small regressions also appear in some brightness, gamma, and contrast conditions.
- This is a single seeded Bottle-category run. The bootstrap intervals quantify image resampling uncertainty for these test examples, not variation across model training seeds or production lines.

## Artifacts

- Full per-condition metrics and confusion matrices: `experiments/results/robustness_comparison.json` and `.csv`.
- Per-defect metrics: `experiments/results/robustness_per_defect.json` and `.csv`.
- Condition plots and galleries: `visualization/graphs/robustness_model_comparison.png`, `robustness_confusion_matrices.png`, and `visualization/robust_heatmaps/`.
