# Baseline PatchCore evaluation

- Test images: 83 (63 anomalous, 20 normal)
- Device: `cpu`
- Thresholds were calibrated from held-out normal training images only.

## Image-level anomaly detection

- image_level_auroc: 1.000000
- image_level_accuracy: 1.000000
- image_level_precision: 1.000000
- image_level_recall: 1.000000
- image_level_f1: 1.000000
- image_level_threshold: 20.411345

## Pixel-level anomaly localization

- pixel_level_auroc: 0.984853
- pixel_level_pro_auc_fpr_0_30: 0.954088
- pixel_threshold: 17.272108
- pixel_level_precision: 0.455010
- pixel_level_recall: 0.980470
- pixel_level_f1: 0.621567

## Interpretation

mAP is not reported because this model is an anomaly detector and the dataset evaluation here is image/pixel localization, not bounding-box detection.
