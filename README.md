# Robust Industrial Defect Detection Under Changing Lighting

Research project comparing clean-trained and lighting-augmented PatchCore-style anomaly detection on official MVTec AD Bottle images.

## Verified project state

Both models are trained and evaluated. The controlled comparison covers 12 lighting conditions. Dataset validation and all 8 unit tests pass. The official pretrained ResNet-50 V2 checkpoint was hash-verified and loaded. The MP4 demo is rendered and decode-verified. See `MASTER_EXECUTION_STATUS.md` and `reports/final_research_report.md`.

## Environment and reproducibility

Use Python 3.12 and install `requirements.txt` into `.venv`.

```sh
source .venv/bin/activate
python scripts/verify_environment.py
python scripts/validate_dataset.py
python -m unittest discover -s tests -v
python scripts/verify_pretrained_backbone.py
python scripts/run_project.py --category bottle --device auto
```

The runner is restart-safe: it reuses existing valid checkpoints and result artifacts rather than retraining or overwriting them. To deliberately create a new training run, preserve the current checkpoint first and select a new output directory in the corresponding trainer. Training uses MPS when available, with CPU fallback. This execution used CPU because MPS was not available.

The ImageNet weights are `ResNet50_Weights.IMAGENET1K_V2`; the official file is cached at `data/cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth`. The verified SHA-256 is recorded in `experiments/results/pretrained_backbone_verification.json`.

## Method

MVTec AD is a normal-only anomaly detection benchmark. Both models use frozen pretrained ResNet-50 V2 layer 2/3 patch features and a bounded patch memory. Model A uses clean normal features; Model B uses balanced clean and lighting-transformed normal features. Only official `train/good` files contribute to fitting. Defect test images and masks are used only for evaluation. Model thresholds are calibrated from held-out normal training images and remain fixed across conditions. See `PROJECT_REQUIREMENTS.md` and `visualization/architecture/architecture.mmd`.

## Results and application

- Checkpoints: `models/baseline/bottle/`, `models/robust/bottle/`
- Metrics: `experiments/results/`
- Baseline and paired A/B visualizations: `visualization/graphs/`, `visualization/comparisons/`, `visualization/robust_heatmaps/`
- Interactive dashboard and factory simulation: `streamlit run dashboard/app.py`
- Final rendered MP4: `visualization/simulation_video/research_simulation.mp4`
- Research report: `reports/final_research_report.md`

The dashboard runs actual checkpoint inference, comparison mode, lighting controls, inspection history, and a simulated conveyor. Its interactions passed Streamlit AppTest. This Codex execution sandbox does not allow binding a local listening socket; launch the Streamlit command in a normal local terminal to use the browser UI.

## Data and license

The official archive is not redistributed by this repository. Follow the MVTec AD license and retain the archive's license/readme. The validated layout and counts are documented in `DATASET_SETUP.md` and `reports/dataset_validation_report.md`.

## Lighting-aware thresholds

`python scripts/calibrate_lighting_thresholds.py` recalibrates both models' decision thresholds on held-out normal images under lighting variation and reruns the 12-condition comparison (~5 min on CPU). Model B's worst-condition balanced accuracy rises from 0.50 to 0.92 (0 false alarms; 118 of 756 defect decisions missed, mostly contamination). See `reports/threshold_calibration_report.md`.

## Class demo (frontend + backend views)

Run `python demo/server.py` (or double-click `demo/start_demo.command`) and open http://localhost:8000. If Python is unavailable, `demo/demo_offline.html` is a self-contained backup that replays recorded real inferences. See `demo/README.md` for the run-of-show.
