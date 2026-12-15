# Experimental results

## Run identity

One reproducible CPU run on official MVTec AD Bottle, seed 42 for fitting and seed 310 for test transforms/bootstrap. Model A used a 4,096-vector random coreset from 178 normal fit images. Model B used a 4,088-vector memory (2,048 clean + 2,040 augmented) and 1,780 fit-subset lighting variants. Both used 31 separate normal calibration images. Test conditions were applied identically to the same 83 official test images; no test examples were used for fitting or threshold choice.

## Clean test results

| Metric | Model A | Model B |
|---|---:|---:|
| Image AUROC | 1.0000 | 1.0000 |
| Image accuracy | 1.0000 | 0.9880 |
| Image precision | 1.0000 | 0.9844 |
| Image recall | 1.0000 | 1.0000 |
| Image F1 | 1.0000 | 0.9921 |
| Pixel AUROC | 0.9849 | 0.9847 |
| PRO@FPR≤0.30 | 0.9541 | 0.9536 |
| Pixel precision | 0.4550 | 0.4378 |
| Pixel recall | 0.9805 | 0.9842 |
| Pixel F1 | 0.6216 | 0.6061 |
| Mean CPU inference time | 19.77 ms/image | 19.60 ms/image |

Image/pixel thresholds were calibrated from the 31 held-out normal training images (99th percentile of image scores; 99.5th percentile of normal pixel scores). Pixel precision is lower than recall at this fixed conservative threshold; thresholds were not tuned on test labels.

## Controlled lighting findings

The clearest measured gain was under synthetic soft shadow: image AUROC rose from 0.7040 (Model A) to 0.9571 (Model B), and pixel AUROC from 0.9473 to 0.9759. Under the seeded combined condition, image AUROC rose from 0.9333 to 0.9952 and pixel AUROC from 0.9765 to 0.9819.

Clean performance was nearly unchanged (image AUROC 1.0000 for both; pixel AUROC 0.9849 vs 0.9847). Model B had small image-AUROC regressions under 50% brightness reduction (−0.0008), underexposure (−0.0008), and reduced contrast (−0.0008); other ordinary photometric conditions were nearly tied. Therefore the result supports a condition-specific improvement under shadow and the combined transform, not a universal benefit.

The complete 12-condition metric tables, 300-resample stratified image-AUROC bootstrap intervals, per-defect breakdown, and confusion matrices are in `controlled_experiment_report.md` and `experiments/results/`.
