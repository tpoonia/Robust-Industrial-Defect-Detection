# Dataset and metric methodology

MVTec AD Bottle is an unsupervised anomaly detection and localization benchmark. Its train split contains only good images; test categories provide image labels and pixel masks. The current project therefore fits PatchCore-style normal patch memories using only `train/good`, and reserves all official test images and masks for final evaluation.

## Metrics

- **Image anomaly detection:** image score is computed from the largest 1% of pixels in the anomaly map. Report image AUROC. Fixed-threshold precision/recall/F1 use the image threshold calibrated from held-out normal training images.
- **Pixel localization:** compare anomaly maps to official defect masks using pixel AUROC, PRO up to 30% false-positive rate, and pixel precision/recall/F1 at a threshold calibrated from held-out normal training pixels. Normal images use empty masks.
- **mAP:** not applicable. There are no box annotations, and anomaly scores must not be relabeled as detector mAP.

The controlled comparison applies each photometric lighting condition to the same sorted official test images for both models, uses the same deterministic transform seed per image, and leaves masks unchanged because transforms do not alter geometry. Model thresholds are frozen before test evaluation; no threshold is selected from test labels.

The Bottle data validates: 209 normal train images, 20 normal test images, 63 defective test images, and 63 matching masks. Both trained checkpoints and the 12-condition controlled comparison now exist. Measured results and methodological limits are in `reports/controlled_experiment_report.md` and `reports/final_research_report.md`.
