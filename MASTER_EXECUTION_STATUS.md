# Master execution status

Updated 2026-10-31 after completing Model A/B training, controlled evaluation, visualization, dashboard interaction checks, documentation, and MP4 verification. The weight-download blocker is resolved. Dashboard package resolution was repaired by adding a repository-root bootstrap before its `src` imports; exact imports and checkpoint-backed AppTest interactions passed.

## Verified environment and data

- Python 3.12.15 arm64; PyTorch 2.15.0; torchvision 0.29.2; NumPy 2.5.4; SciPy 1.18.1; scikit-learn 1.9.1; Pillow 12.3.0; OpenCV 4.14.0; Matplotlib 3.11.2; pandas 3.1.0; PyYAML 6.0.3; Streamlit 1.66.1; imageio 2.38.1.
- Tensor operation and CNN forward pass passed. MPS is built but unavailable in this runtime; CPU was used. CUDA unavailable.
- Official MVTec AD Bottle validates: 209 normal training, 20 normal test, 63 defective test, and 63 matching masks; all 292 images and masks are readable at 900×900.
- All 8 existing unit tests pass through `python -m unittest discover -s tests -v`.
- No standalone proposal PDF was present; project scope was drawn from `PROJECT_REQUIREMENTS.md`, README, architecture and phase/report files.

## Official pretrained checkpoint verification

- Enum: `ResNet50_Weights.IMAGENET1K_V2`.
- File: `data/cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth` (102,540,417 bytes).
- Full SHA-256: `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`; torchvision hash check passed.
- Real `train/good/000.png` feature extraction passed on CPU, producing finite `[1,1536,16,16]` PatchCore embeddings.
- Evidence: `experiments/results/pretrained_backbone_verification.json`.

## Phase status

| Phase | Status | Verified result |
|---|---|---|
| 1. Project audit | Complete | Required docs, implementation, scripts, outputs, dashboard, tests, reports, data, and checkpoint directories inspected. Stale autoencoder claims and genuine mask/plot/dashboard implementation bugs were corrected. |
| 2. Environment/data | Complete | Dataset PASS; runtime, tensor/CNN smoke test and all 8 tests passed; CPU fallback used. |
| 3. Model A | Complete | `models/baseline/bottle/patchcore_bottle.pt`; 178 fit + 31 calibration normal images; 4,096 vectors; fitting/calibration 6.60 s. Official 83-image test evaluation generated metrics, reports, ROC/confusion plots, and heatmaps. |
| 4. Model B | Complete | `models/robust/bottle/patchcore_bottle_robust.pt`; 2,090 variants generated, 1,780 fit-subset variants used; 2,048 clean + 2,040 augmented vectors; 131.66 s total on CPU; baseline hash unchanged. 12/12 repeated inference checks passed. |
| 5. Controlled comparison | Complete | 24 rows across 12 conditions, same 83 test images, fixed normal-derived thresholds. Shadow image AUROC A 0.7040 / B 0.9571; combined A 0.9333 / B 0.9952; clean image AUROC both 1.0000. Full metrics, confidence intervals, confusion, per-defect and timing files saved. |
| 6. Visualization | Complete | Baseline galleries, 12 robust condition maps, metric/confusion graphs, and paired A/B panels for clean/shadow/combined generated and inspected. |
| 7. Factory simulation | Complete in-process | Real inference, Model A/B comparison, lighting, speed, next-bottle, pause and reset controls passed Streamlit AppTest. |
| 8. MP4 | Complete | Rendered `visualization/simulation_video/research_simulation.mp4`; 1920×1080, 24 fps, 16 seconds, 384 frames; all frames decoded. |
| 9. Dashboard | Import repair complete; in-process verified | `from src.augmentation.lighting_augmentation import apply_lighting` and dashboard internal imports passed. AppTest rendered all six tabs with no exceptions; genuine baseline, baseline+robust comparison, real image upload/inference and heatmaps, lighting control, speed, next, pause/reset were exercised. A direct server launch still cannot bind a socket in this sandbox (`PermissionError` before app serving). |
| 10. Documentation | Complete | README, requirements mapping, methodology, model reports, controlled experiment report, full research report, presentation outline, limitations, and final execution report reconciled to measured outputs. |
| 11. Final QA | Complete | Dataset PASS; 8 tests pass; both checkpoints reloaded and made direct finite 256×256 inferences on real normal and defect images; 24 comparison rows and three paired galleries verified; MP4 fully decoded as 384 1080p frames at 24 fps; restart-safe runner preserved both checkpoint hashes. Manifest: `experiments/results/final_qa.json`. |
| 12. Deliverables | Complete | Model checkpoints, configs, training metadata, metrics, visualizations, interactive dashboard, MP4, research report, README, and final report are present. Browser server launch remains environment-limited as noted below. |

## Notable implementation fixes during execution

- Evaluator now pairs official `<image-stem>_mask.png` names and was exercised against all 63 defect samples.
- Plotting uses current Matplotlib colormap API and correct local score variable references.
- Reused anomaly maps for scoring to avoid duplicate nearest-neighbor passes; comparisons record mean inference milliseconds.
- Controlled conditions explicitly include overexposure and underexposure.
- Added paired A/B real-image heatmaps with shared scale, and updated MP4 renderer to include these panels.
- Dashboard heatmaps convert raw anomaly distances to display-safe RGB; simulation controls now support start/pause/reset, speed, model comparison, lighting, next bottle, and history.
- Model trainers refuse to overwrite existing checkpoints. `scripts/run_project.py` reuses completed artifacts and proceeds through missing stages.
- Model B checkpoint/config metadata distinguishes 2,090 generated variants from 1,780 fit variants; a backup was kept for the metadata-only checkpoint rewrite.

## Remaining execution-environment limitation

The dashboard import defect is fixed in `dashboard/app.py`. The Streamlit source and model-backed interactions pass in-process AppTest. A direct launch on `127.0.0.1:18501` still fails at socket bind with `PermissionError: [Errno 1] Operation not permitted`, before app code can serve a request; this is imposed by the Codex execution sandbox. To refresh the user's browser-served app, restart the local process from the project root with `source .venv/bin/activate && streamlit run dashboard/app.py`.

## Dashboard import repair — 2026-10-31

- Root cause: invoking `streamlit run dashboard/app.py` places the script directory on Python's import path; the repository root was not guaranteed to be present, so `src` could not resolve. The source tree already contains `src/__init__.py` and package initializers for its subpackages. No `pyproject.toml`, `setup.py`, or `setup.cfg` provides editable installation configuration.
- Corrective action: `dashboard/app.py` now resolves its project root from `__file__` and prepends that path to `sys.path` before importing `src`. This is independent of the user's home-directory path and does not duplicate source files.
- Verification: required lighting import passed; dashboard internal model/data/evaluation/inference imports passed; Streamlit AppTest rendered all six tabs without exceptions and ran actual Model A, Model A/B comparison, and uploaded-image inference with both saved checkpoints. The baseline and robust checkpoint files, result CSVs, heatmaps, and MP4 were not written by this repair.
- Browser launch: attempted from this environment and blocked at socket binding (`PermissionError: [Errno 1] Operation not permitted`). This confirms the sandbox limitation, not an application import failure. Restart Streamlit locally to load the updated file.

## Pipeline resumption/reproduction

The pretrained weights, checkpoints, evaluation outputs, and MP4 are already verified. From the project root:

```sh
python scripts/verify_pretrained_backbone.py
python scripts/run_project.py --category bottle --device auto
```

The runner reuses existing checkpoints/results rather than overwriting or retraining them. See `reports/FINAL_PROJECT_COMPLETION_REPORT.md` for the delivered-model summary.


## Lighting-aware threshold calibration (added 2026-12-14)

The original operating points were the 99th percentile of anomaly scores on 31 clean, held-out normal images. Under shadow this made **both** models reject all 20 good test bottles, despite Model B's image AUROC of 0.957 (vs 0.704). `scripts/calibrate_lighting_thresholds.py` recalibrates on the **same 31 held-out normal training images**, scored clean and under the 10 training-time lighting variants (341 normal scores per model; no test images, conditions or severities used). The clean thresholds were reproduced exactly before recalibration, and all 24 stored image AUROCs were reproduced before metrics were computed. Checkpoints are unchanged; the new thresholds are in `models/*/bottle/calibration_lighting.json`.

| Configuration (12 conditions, 996 decisions) | Threshold | False alarms /240 | Missed /756 | Worst-condition balanced acc. |
|---|---|---|---|---|
| A · clean threshold | 20.41 | 27 | 0 | 0.500 |
| A · lighting-aware | 35.81 | 0 | 672 | 0.532 |
| B · clean threshold | 20.18 | 33 | 0 | 0.500 |
| **B · lighting-aware** | **27.92** | **0** | **118** | **0.921** |

Shadow, Model B: 20/20 false alarms → 0/20, with 10/63 defects missed (9 of them contamination). The 2×2 shows that the augmented memory bank and the lighting-aware threshold are complementary: recalibrating Model A the same way destroys its recall, because its normal scores are not stable under lighting. Remaining cost: about 16% of defects missed, concentrated in subtle contamination. Full details: `reports/threshold_calibration_report.md`, `experiments/results/threshold_calibration_comparison.json`, `visualization/graphs/threshold_calibration_comparison.png`.
