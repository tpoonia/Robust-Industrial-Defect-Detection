# Project presentation outline

## Slide 1 — Research question

Does lighting augmentation improve industrial anomaly detection under controlled illumination changes?

## Slide 2 — Dataset and task

Official MVTec AD Bottle: 209 normal training, 20 normal test, and 63 defective test images with 63 masks. All 292 images and all masks are readable at 900×900. Training uses only `train/good`.

## Slide 3 — Model A and Model B

Both use frozen pretrained ImageNet ResNet-50 V2 patch features. Model A uses a clean normal memory; Model B uses a balanced clean/lighting-variant normal memory. Held-out normal training images calibrate thresholds.

## Slide 4 — Lighting protocol

Both checkpoints receive the same official test files under 12 conditions: clean, three brightness reductions, brightness increase, overexposure, underexposure, gamma variation, reduced contrast, shadow, uneven illumination, and combined lighting.

## Slide 5 — Measured findings

Clean image AUROC: 1.0000 for both. Shadow image AUROC: Model A 0.7040, Model B 0.9571. Combined lighting image AUROC: 0.9333 vs 0.9952. Clean pixel AUROC: 0.9849 vs 0.9847. Other conditions are near-tied with small measured regressions in some shifts.

## Slide 6 — Localization

Show `visualization/comparisons/localization_shadow.png`: original, shifted image, official mask, both heatmaps and overlays, with real checkpoint scores and calibrated thresholds.

## Slide 7 — Interactive inspection and demonstration

Launch `streamlit run dashboard/app.py`. Use live factory, compare-both mode, lighting changes, upload inspection, and real-time prediction history. The conveyor animation is a simulation; predictions use trained checkpoints.

## Slide 8 — Conclusion and limits

The single seeded Bottle run shows a substantial gain for shadows and combined lighting, without clean image AUROC loss. It does not establish general factory robustness; additional categories, seeds, and real lighting data are needed.

Full results and methodology: `reports/final_research_report.md` and `reports/controlled_experiment_report.md`.
