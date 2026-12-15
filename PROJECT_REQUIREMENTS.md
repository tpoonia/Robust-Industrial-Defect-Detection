# Project requirements and implementation map

The master project prompt is the operative proposal. No separate proposal PDF was present in the repository during the audit. The checked-in project is scoped to the verified MVTec AD Bottle category. This is an unsupervised anomaly detection task: official `train/good` samples are used for fitting, and official test defect labels/masks are evaluation-only.

| Requirement | Current implementation | Verification/status |
|---|---|---|
| Environment and data integrity | `scripts/verify_environment.py`, `scripts/validate_dataset.py` | Environment tensor/CNN smoke test passed; Bottle validation passed with 292 images and 63 paired masks. MPS is unavailable in this runtime; CPU fallback. |
| Baseline model | Frozen ImageNet ResNet-50 V2 layer 2/3 features, patch memory, nearest-neighbor score/map in `src/models/patchcore.py` and `src/training/train_baseline.py` | Trained and checkpoint load/inference verified. Coreset uses deterministic random sampling, not canonical greedy k-center. |
| Baseline evaluation | `src/evaluation/evaluate_baseline.py` | Image/pixel AUROC, PRO, calibrated threshold metrics, ROC/confusion plots, and actual-image localization galleries generated. Official `<stem>_mask.png` lookup fixed. |
| Lighting augmentation | `src/augmentation/lighting_augmentation.py`, `augmentation_pipeline.py` | Seeded photometric transforms; data generation rejects non-`train/good` sources. Existing tests pass. |
| Lighting-robust model | `src/training/train_robust.py` | Trained from normal-only clean/augmented features; bounded bank and baseline hash integrity verified. |
| Controlled comparison | `src/evaluation/compare_models.py` | Completed on identical held-out files across 12 conditions; fixed train-calibrated thresholds; image/pixel AUROC, PRO, precision/recall/F1, confusion matrices, bootstrap intervals, inference timing, and per-defect outputs. |
| Dashboard and factory simulation | `dashboard/app.py`, `dashboard/components/patchcore.py` | Real model inference and comparison mode verified via Streamlit AppTest, including lighting, speed, next/pause/reset, upload inspection, and augmentation lab. Browser server launch is sandbox-limited. |
| Video | `scripts/render_research_video.py` | Result-driven MP4 rendered at 1920×1080, 24 fps, 16 s; all 384 frames decoded successfully. |
| Reports and reproducibility | `reports/`, experiment configurations, `MASTER_EXECUTION_STATUS.md` | Measured baseline, robust, comparison, full research, and final execution reports updated. |

## Method decisions

- Do not train on test images. Test lighting variants are evaluation-only copies; pixel masks retain their geometry because transformations are photometric.
- Use MVTec image/pixel localization metrics. mAP is not reported because there are no bounding boxes.
- Calibrate thresholds on a deterministic held-out subset of official normal training images; freeze them for all test conditions.
- Keep Model A and Model B feature architecture and evaluation conditions the same. Model B changes only the normal feature bank through lighting augmentation.
- Do not claim performance until checkpoints and measured outputs exist.

## Remaining verification limitation

The validated dataset, pretrained weights, both checkpoints, controlled comparison, visual outputs, and rendered MP4 are complete. Streamlit AppTest exercises the dashboard using genuine checkpoint inference. This Codex execution sandbox rejects local socket binding, so final browser-based launch should be confirmed from a normal local terminal. See `reports/limitations.md`.
