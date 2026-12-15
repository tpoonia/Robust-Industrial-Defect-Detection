# Final project completion report

**Project:** Robust Industrial Defect Detection Under Changing Lighting  
**Project leads:** Tushar Poonia and Nandan N  
**Status:** All model, experiment, visualization, dashboard-interaction, documentation, and MP4 deliverables completed and verified. The dashboard's `src` import failure is repaired and model-backed in-process interactions pass. Browser-server binding could not be exercised from the socket-restricted Codex sandbox; restart locally with the launch command below.

## Models and training

### Model A — baseline PatchCore

- Frozen ImageNet-pretrained ResNet-50 V2 layer 2/3 patch features, 1,536-dimensional vectors on a 16×16 grid, nearest-neighbor anomaly maps, and top-1%-mean image score.
- Fit from **178** original normal Bottle images; **31** held-out normal training images calibrated thresholds.
- Memory bank: 4,096 vectors.
- Checkpoint: `models/baseline/bottle/patchcore_bottle.pt`.
- Fitting/calibration duration: 6.60 s on CPU.

### Model B — lighting-robust PatchCore

- Same encoder and scoring method; memory bank contains 2,048 clean plus 2,040 augmented vectors (4,088 total).
- Ten deterministic lighting transforms were generated for the 209 original normal images: brightness reduction, low gamma, low contrast, soft shadow, uneven illumination, overexposure, underexposure, brightness+gamma, shadow+contrast, and exposure+brightness.
- **2,090** augmented files were generated. **1,780** fit-subset variants (178 originals × 10) contributed to Model B; calibration images were excluded from the memory.
- Checkpoint: `models/robust/bottle/patchcore_bottle_robust.pt`.
- Total training/augmentation duration: 131.66 s on CPU.
- Model A checkpoint hash remained unchanged during Model B training.

## Dataset, hardware, and verified inference

- Official MVTec AD Bottle: 209 normal train, 20 normal test, 63 defective test images, 63 matching masks; all 292 images and masks readable at 900×900.
- Python 3.12.15 arm64, PyTorch 2.15.0, torchvision 0.29.2. The official ResNet-50 V2 checkpoint loaded after full SHA-256 verification (`11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`).
- PyTorch MPS was built but unavailable; CPU fallback was used. CUDA is unavailable.
- Pretrained feature extraction passed on real `train/good/000.png`, producing finite `[1,1536,16,16]` features.
- Model B inference repeatability passed for 12/12 cases across three real test images. Model A evaluated all 83 official test images. Both models completed the same-image 12-condition comparison.

## Measured results

Clean official test condition:

| Metric | Model A | Model B |
|---|---:|---:|
| Image AUROC | 1.0000 | 1.0000 |
| Image precision / recall / F1 | 1.0000 / 1.0000 / 1.0000 | 0.9844 / 1.0000 / 0.9921 |
| Pixel AUROC | 0.9849 | 0.9847 |
| PRO@FPR≤0.30 | 0.9541 | 0.9536 |
| Pixel precision / recall / F1 | 0.4550 / 0.9805 / 0.6216 | 0.4378 / 0.9842 / 0.6061 |
| Mean CPU inference | 19.77 ms/image | 19.60 ms/image |

Measured image AUROC under shadow was **0.7040 (A)** and **0.9571 (B)**; under combined lighting it was **0.9333 (A)** and **0.9952 (B)**. Model B retained clean image AUROC but had small regressions under 50% brightness reduction, underexposure, and reduced contrast. This is condition-specific evidence from one seeded Bottle run, not a universal robustness claim. Full results are in `reports/controlled_experiment_report.md` and `experiments/results/`.

## Visuals, application, and documentation

- Baseline heatmaps/ROC/confusion: `visualization/baseline_heatmaps/`, `visualization/graphs/`.
- Paired Model A/B localization panels: `visualization/comparisons/localization_{clean,shadow,combined}.png`.
- Per-condition robust maps: `visualization/robust_heatmaps/`.
- Interactive factory/dashboard: `dashboard/app.py`, launch with `streamlit run dashboard/app.py` from the project root.
- Root cause repaired: Streamlit did not guarantee that the repository root was on `sys.path` when it executed `dashboard/app.py`; therefore `src` failed to import. Existing `src` package initializers were present, but no editable-install project configuration existed. The app now adds the root derived from `Path(__file__)` before any internal `src` imports.
- Import verification passed: `python -c "from src.augmentation.lighting_augmentation import apply_lighting; print('Import successful')"` printed `Import successful`; dashboard model/data/evaluation/inference imports also passed.
- Streamlit AppTest rendered all six dashboard tabs with zero app exceptions, ran genuine Model A inference, compared both checkpoints under changed lighting, and accepted a real Bottle test image upload with both model predictions/heatmaps. The existing lighting, speed, next-bottle, pause, and reset controls were also exercised in AppTest.
- Final MP4: `visualization/simulation_video/research_simulation.mp4`. Verified 1920×1080, 24 fps, 16 seconds, 384 frames, all frames decoded.
- Full research report: `reports/final_research_report.md`.
- Final QA manifest: `experiments/results/final_qa.json` (checkpoint hashes, direct inference, comparison coverage, paired visuals, MP4 decode verification).

## Remaining limitations

- One category and one training seed; the image bootstrap does not quantify retraining variance.
- Random coreset selection is a bounded PatchCore-style approximation, not greedy k-center.
- Synthetic photometric changes do not capture all physical optics, cameras, or production lighting.
- Pixel precision is modest at the fixed normal-calibrated threshold.
- The conveyor is a visual simulation, not a physical digital twin.
- Dashboard source repair changed only `dashboard/app.py`; trained checkpoints, experimental result CSVs, heatmaps, metrics, and the MP4 were not modified. The sandbox rejects local listening sockets, so browser-facing launch remains unverified here (`PermissionError` on socket bind before serving). Restart the existing Streamlit process in a normal local terminal from the project root with `source .venv/bin/activate && streamlit run dashboard/app.py` to load the fix.

## Reproduction

```sh
source .venv/bin/activate
python scripts/verify_environment.py
python scripts/validate_dataset.py
python -m unittest discover -s tests -v
python scripts/verify_pretrained_backbone.py
python scripts/run_project.py --category bottle --device auto
```

The runner reuses existing checkpoints and result artifacts. To train a new run, preserve current checkpoints and select new output paths through the Python trainer functions. Do not use test data for fitting or choose thresholds from test labels.
