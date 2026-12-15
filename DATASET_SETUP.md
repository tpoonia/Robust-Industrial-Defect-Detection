# MVTec AD Bottle data

Use the official [MVTec AD dataset page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and follow its license. The archive is not redistributed here. Preserve the extracted file and folder names, including `<stem>_mask.png` ground-truth masks.

## Verified workspace layout

```text
data/raw/mvtec_ad/bottle/
├── train/good/                 209 images
├── test/good/                   20 images
├── test/broken_large/           20 images
├── test/broken_small/           22 images
├── test/contamination/          21 images
└── ground_truth/<defect type>/  63 masks total
```

All 292 images and all 63 masks are readable and 900×900. `python scripts/validate_dataset.py` currently reports **PASS** and refreshes `data/processed/dataset_summary.csv` and `reports/dataset_validation_report.md`.

Training must use only `train/good`. Do not move test files into the training split. The trainer refuses to proceed unless validation passes.
