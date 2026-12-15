# MVTec AD bottle dataset validation report

- Dataset root: `data/raw/mvtec_ad/bottle`
- Bottle category directory exists: **yes**
- Validation status: **PASS**
- Total images found: 292
- Training good images: 209
- Test groups: 4
- Readable image errors: 0
- Ground-truth masks found for anomalous test images: 63
- Missing corresponding masks among discovered defect images: 0
- Summary CSV: `data/processed/dataset_summary.csv`
- Sample visualization: `visualization/graphs/dataset_visualization.png`

## Diagnosis

## Counts by split and category

| Split | Category | Images | Readable | Masks found | Masks missing | Dimensions |
|---|---:|---:|---:|---:|---:|---|
| train | good | 209 | 209 | 0 | 0 | 900x900:209 |
| test | broken_large | 20 | 20 | 20 | 0 | 900x900:20 |
| test | broken_small | 22 | 22 | 22 | 0 | 900x900:22 |
| test | contamination | 21 | 21 | 21 | 0 | 900x900:21 |
| test | good | 20 | 20 | 0 | 0 | 900x900:20 |

## Integrity notes

MVTec AD training images in this category should be defect-free. Test folder names other than `good` are image-level anomalous classes. Pixel masks are expected under `ground_truth/<defect_category>/` and are paired to test images by filename stem. Validation does not alter or fabricate source data.
