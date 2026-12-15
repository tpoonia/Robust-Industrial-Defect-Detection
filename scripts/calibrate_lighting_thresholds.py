"""Lighting-aware threshold calibration + controlled re-evaluation.

Problem it addresses: thresholds were calibrated on clean held-out normal images
only. Under shadow both models then flagged all 20 good test bottles, even
though Model B ranked images far better (AUROC 0.70 -> 0.96).

Method (no test data used for calibration):
  * Same 31 held-out normal *training* images the trainers used for calibration
    (seed-42 shuffle, 15 %), so nothing new is taken from the test split.
  * Each is scored clean and under the 10 training-time lighting variants
    (severity 0.4, seeds disjoint from training and test seeds).
  * Image threshold = 99th percentile of the pooled 341 normal scores;
    pixel threshold = 99.5th percentile of pooled normal pixels — the same
    quantiles as the original clean calibration.
  * Applied to BOTH models (2x2 design) so the effect of the threshold is
    separated from the effect of the augmented memory bank.

Evaluation re-uses the exact test protocol of src/evaluation/compare_models.py
(83 official test images, 12 conditions, seed 310 + 1009*i, severity 0.45) and
asserts that the clean-threshold results reproduce robustness_comparison.json.

Checkpoints are never modified. New thresholds are written next to them as
calibration_lighting.json.

    python scripts/calibrate_lighting_thresholds.py
"""
import csv, json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_auc_score, confusion_matrix

from src.models.patchcore import checkpoint_load
from src.augmentation.lighting_augmentation import apply_lighting
from src.evaluation.compare_models import CONDITIONS, transform_test
from src.evaluation.evaluate_baseline import _mask_path, SIZE
from src.data.mvtec import samples

CAL_VARIANTS = ['brightness_down', 'gamma_low', 'contrast_low', 'shadow_soft', 'uneven_illumination',
                'overexposure', 'underexposure', 'brightness_gamma', 'shadow_contrast', 'exposure_brightness']
CAL_SEVERITY = 0.4
CAL_SEED = 5000           # training aug used 2026+i, test uses 310+1009*i
IMAGE_Q, PIXEL_Q = 0.99, 0.995
TEST_SEED = 310
DATA_ROOT = ROOT / 'data/raw/mvtec_ad'
CKPT = {'baseline': ROOT / 'models/baseline/bottle/patchcore_bottle.pt',
        'robust': ROOT / 'models/robust/bottle/patchcore_bottle_robust.pt'}
TF = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor()])


def calibration_files(seed=42, fraction=0.15):
    """Reproduce the trainers' held-out split (train_baseline.py / train_robust.py)."""
    rows = sorted(p for p in (DATA_ROOT / 'bottle/train/good').iterdir() if p.suffix.lower() == '.png')
    order = list(range(len(rows))); random.Random(seed).shuffle(order)
    ncal = max(1, int(round(len(rows) * fraction)))
    return [rows[i] for i in order[:ncal]]


@torch.inference_mode()
def score(model, image):
    amap = model.anomaly_map(TF(image).unsqueeze(0))
    return float(model.score_from_map(amap)[0]), amap[0, 0].numpy()


def calibrate(models):
    files = calibration_files()
    out = {}
    for name, (model, state) in models.items():
        t = time.perf_counter()
        clean_scores, all_scores, pixels = [], [], []
        for i, f in enumerate(files):
            with Image.open(f) as im: orig = im.convert('RGB')
            s, m = score(model, orig); clean_scores.append(s); all_scores.append(s); pixels.append(m.ravel())
            for v, variant in enumerate(CAL_VARIANTS):
                s, m = score(model, apply_lighting(orig, variant, CAL_SEVERITY, CAL_SEED + 97 * v + i))
                all_scores.append(s); pixels.append(m.ravel())
        pix = np.concatenate(pixels)
        clean_thr = float(np.quantile(clean_scores, IMAGE_Q))
        orig_thr = float(state['calibration']['image_threshold'])
        if abs(clean_thr - orig_thr) > 1e-3:
            raise RuntimeError(f'{name}: calibration split not reproduced ({clean_thr:.4f} vs checkpoint {orig_thr:.4f})')
        out[name] = {
            'image_threshold': float(np.quantile(all_scores, IMAGE_Q)),
            'pixel_threshold': float(np.quantile(pix, PIXEL_Q)),
            'clean_image_threshold': orig_thr,
            'clean_pixel_threshold': float(state['calibration']['pixel_threshold']),
            'reproduced_clean_image_threshold': clean_thr,
            'image_quantile': IMAGE_Q, 'pixel_quantile': PIXEL_Q,
            'calibration_images': [f.name for f in files], 'n_calibration_images': len(files),
            'lighting_variants': CAL_VARIANTS, 'variant_severity': CAL_SEVERITY, 'variant_seed_base': CAL_SEED,
            'n_normal_scores': len(all_scores),
            'normal_score_stats': {'min': float(np.min(all_scores)), 'median': float(np.median(all_scores)), 'max': float(np.max(all_scores))},
            'seconds': round(time.perf_counter() - t, 1),
            'note': 'Held-out normal training images only; no test images used. Checkpoint unchanged.',
        }
        print(f'[calibrate] {name}: clean thr {orig_thr:.3f} (reproduced {clean_thr:.3f}) -> lighting-aware thr '
              f'{out[name]["image_threshold"]:.3f}; pixel {out[name]["clean_pixel_threshold"]:.3f} -> {out[name]["pixel_threshold"]:.3f}', flush=True)
    return out


def evaluate(models, cal):
    rows = samples('bottle', 'test', str(DATA_ROOT))
    prepared = []
    for path, label, kind in rows:
        with Image.open(path) as im: orig = im.convert('RGB')
        mask = np.zeros((SIZE, SIZE), bool)
        if label:
            with Image.open(_mask_path(str(DATA_ROOT), kind, path)) as mi:
                mask = np.asarray(transforms.Resize((SIZE, SIZE), interpolation=transforms.InterpolationMode.NEAREST)(mi.convert('L'))) > 0
        prepared.append((int(label), orig, mask))
    labels = np.array([p[0] for p in prepared]); gt = np.concatenate([p[2].ravel() for p in prepared])
    reference = {(r['model'], r['condition']): r for r in json.loads((ROOT / 'experiments/results/robustness_comparison.json').read_text())['results']}
    records = []
    for cond in CONDITIONS:
        t = time.perf_counter()
        scores = {m: [] for m in models}; maps = {m: [] for m in models}
        for i, (label, orig, mask) in enumerate(prepared):
            x = transform_test(orig, cond, TEST_SEED + 1009 * i)
            for m, (model, _) in models.items():
                s, a = score(model, x); scores[m].append(s); maps[m].append(a.ravel())
        for m in models:
            sc = np.array(scores[m]); pm = np.concatenate(maps[m])
            auroc = float(roc_auc_score(labels, sc))
            ref = reference[(m, cond)]['image_auroc']
            if abs(auroc - ref) > 1e-4:
                raise RuntimeError(f'{m}/{cond}: AUROC {auroc:.5f} does not reproduce stored {ref:.5f}')
            for calib, ithr, pthr in (('clean', cal[m]['clean_image_threshold'], cal[m]['clean_pixel_threshold']),
                                      ('lighting_aware', cal[m]['image_threshold'], cal[m]['pixel_threshold'])):
                pred = sc >= ithr
                tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
                ptp = int(np.sum((pm >= pthr) & gt)); pfp = int(np.sum((pm >= pthr) & ~gt)); pfn = int(np.sum((pm < pthr) & gt))
                pp = ptp / (ptp + pfp) if ptp + pfp else 0.0; pr = ptp / (ptp + pfn) if ptp + pfn else 0.0
                prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
                records.append({
                    'model': m, 'calibration': calib, 'condition': cond, 'image_threshold': ithr, 'pixel_threshold': pthr,
                    'image_auroc': auroc, 'accuracy': float((tp + tn) / len(labels)),
                    'balanced_accuracy': float(0.5 * (tn / (tn + fp) + tp / (tp + fn))),
                    'precision': float(prec), 'recall': float(rec), 'f1': float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
                    'false_alarms': int(fp), 'false_alarm_rate': float(fp / (tn + fp)), 'missed_defects': int(fn),
                    'miss_rate': float(fn / (tp + fn)), 'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
                    'pixel_precision': pp, 'pixel_recall': pr, 'pixel_f1': (2 * pp * pr / (pp + pr)) if pp + pr else 0.0,
                    'n_images': int(len(labels)), 'n_good': int((labels == 0).sum()), 'n_defective': int((labels == 1).sum()),
                })
        print(f'[evaluate] {cond:20s} done in {time.perf_counter()-t:.0f}s', flush=True)
    return records


def summarize(records):
    out = {}
    for m in ('baseline', 'robust'):
        for c in ('clean', 'lighting_aware'):
            rs = [r for r in records if r['model'] == m and r['calibration'] == c]
            out[f'{m}/{c}'] = {
                'mean_balanced_accuracy': float(np.mean([r['balanced_accuracy'] for r in rs])),
                'worst_balanced_accuracy': float(np.min([r['balanced_accuracy'] for r in rs])),
                'total_false_alarms': int(sum(r['false_alarms'] for r in rs)),
                'total_missed_defects': int(sum(r['missed_defects'] for r in rs)),
                'decisions': int(sum(r['n_images'] for r in rs)),
                'mean_f1': float(np.mean([r['f1'] for r in rs])),
            }
    return out


def plot(records, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    combos = [('baseline', 'clean', '#f59e0b', 'A · clean threshold'), ('baseline', 'lighting_aware', '#b45309', 'A · lighting-aware'),
              ('robust', 'clean', '#22d3ee', 'B · clean threshold'), ('robust', 'lighting_aware', '#0e7490', 'B · lighting-aware')]
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.2)); x = np.arange(len(CONDITIONS)); w = 0.2
    for k, (m, c, col, lab) in enumerate(combos):
        rs = {r['condition']: r for r in records if r['model'] == m and r['calibration'] == c}
        axs[0].bar(x + (k - 1.5) * w, [rs[cd]['false_alarms'] for cd in CONDITIONS], w, color=col, label=lab)
        axs[1].bar(x + (k - 1.5) * w, [rs[cd]['missed_defects'] for cd in CONDITIONS], w, color=col, label=lab)
    for ax, t, lim in ((axs[0], 'False alarms (of 20 good bottles)', 21), (axs[1], 'Missed defects (of 63 defective bottles)', None)):
        ax.set_xticks(x); ax.set_xticklabels(CONDITIONS, rotation=40, ha='right'); ax.set_title(t); ax.grid(axis='y', alpha=.3)
        if lim: ax.set_ylim(0, lim)
    axs[0].legend(fontsize=9)
    fig.suptitle('Effect of lighting-aware threshold calibration (fixed per model, same 83 test images, 12 conditions)')
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def report(cal, records, summary, path):
    get = lambda m, c, cd: next(r for r in records if r['model'] == m and r['calibration'] == c and r['condition'] == cd)
    L = ['# Lighting-aware threshold calibration', '',
         'Generated by `scripts/calibrate_lighting_thresholds.py`. The checkpoints were not modified.', '',
         '## Why', '',
         'The original thresholds came from the 99th percentile of anomaly scores on 31 clean, held-out normal images. '
         'Under shadow, both models then rejected all 20 good test bottles, although Model B ranked images much better (image AUROC 0.70 → 0.96). '
         'The ranking was fixed; the operating point was not.', '',
         '## Method', '',
         f'- Same 31 held-out normal training images (seed-42 split reproduced; clean thresholds match the checkpoints to <1e-3).',
         f'- Each scored clean plus under {len(CAL_VARIANTS)} training-time lighting variants (severity {CAL_SEVERITY}, seeds disjoint from training and test) = {cal["robust"]["n_normal_scores"]} normal scores per model.',
         f'- Image threshold = {int(IMAGE_Q*100)}th percentile; pixel threshold = {PIXEL_Q*100:.1f}th percentile (same quantiles as before).',
         '- No test image, test condition or test severity is used to choose the threshold. It is applied to both models (2×2 design).',
         '- Evaluation uses the exact protocol of `compare_models.py`; all 24 stored image AUROCs were reproduced before metrics were computed.', '',
         '## Thresholds', '', '| Model | Clean-calibrated | Lighting-aware | Pixel (clean → lighting-aware) |', '|---|---|---|---|']
    for m, lab in (('baseline', 'A · clean-trained'), ('robust', 'B · lighting-robust')):
        L.append(f'| {lab} | {cal[m]["clean_image_threshold"]:.2f} | {cal[m]["image_threshold"]:.2f} | {cal[m]["clean_pixel_threshold"]:.2f} → {cal[m]["pixel_threshold"]:.2f} |')
    L += ['', '## Results by condition (false alarms of 20 / missed defects of 63)', '',
          '| Condition | A clean thr | A lighting-aware | B clean thr | B lighting-aware |', '|---|---|---|---|---|']
    for cd in CONDITIONS:
        cells = [f'{get(m,c,cd)["false_alarms"]} / {get(m,c,cd)["missed_defects"]}' for m, c in (('baseline','clean'),('baseline','lighting_aware'),('robust','clean'),('robust','lighting_aware'))]
        L.append(f'| {cd} | ' + ' | '.join(cells) + ' |')
    L += ['', '## Summary over all 12 conditions (996 decisions per configuration)', '',
          '| Configuration | Mean balanced acc. | Worst-condition balanced acc. | Total false alarms (of 240) | Total missed (of 756) |', '|---|---|---|---|---|']
    for k, v in summary.items():
        L.append(f'| {k} | {v["mean_balanced_accuracy"]:.3f} | {v["worst_balanced_accuracy"]:.3f} | {v["total_false_alarms"]} | {v["total_missed_defects"]} |')
    sh = {k: get(*k.split('/'), 'shadow') for k in summary}
    L += ['', '## Interpretation', '',
          f'- Shadow, Model B: false alarms {sh["robust/clean"]["false_alarms"]}/20 → {sh["robust/lighting_aware"]["false_alarms"]}/20, '
          f'missed defects {sh["robust/clean"]["missed_defects"]} → {sh["robust/lighting_aware"]["missed_defects"]}, '
          f'balanced accuracy {sh["robust/clean"]["balanced_accuracy"]:.3f} → {sh["robust/lighting_aware"]["balanced_accuracy"]:.3f}.',
          f'- Shadow, Model A with the same recalibration: false alarms {sh["baseline/clean"]["false_alarms"]}/20 → {sh["baseline/lighting_aware"]["false_alarms"]}/20, '
          f'missed {sh["baseline/clean"]["missed_defects"]} → {sh["baseline/lighting_aware"]["missed_defects"]}, '
          f'balanced accuracy {sh["baseline/clean"]["balanced_accuracy"]:.3f} → {sh["baseline/lighting_aware"]["balanced_accuracy"]:.3f}.',
          '- Raising a threshold trades false alarms for misses; the per-condition table shows where that trade costs recall.',
          '- AUROC values are unchanged by construction (thresholds do not affect ranking).', '',
          '## Limitations', '',
          '- One category (Bottle), one training seed, 20 good test images per condition: one image is 5 percentage points of false-alarm rate.',
          '- The calibration lighting family overlaps the test lighting family (both are synthetic photometric shifts). Real factory lighting may differ; '
          'in deployment the threshold should be calibrated on normal images captured under the line\'s actual lighting range.', '']
    path.write_text('\n'.join(L))


def main():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    t0 = time.perf_counter()
    models = {k: checkpoint_load(p, 'cpu') for k, p in CKPT.items()}
    cal = calibrate(models)
    for m in models:
        (CKPT[m].parent / 'calibration_lighting.json').write_text(json.dumps(cal[m], indent=2))
    records = evaluate(models, cal)
    summary = summarize(records)
    res = ROOT / 'experiments/results'
    (res / 'threshold_calibration_comparison.json').write_text(json.dumps({
        'protocol': 'compare_models.py test protocol (83 images, 12 conditions, seed 310, severity 0.45); thresholds from held-out normal training images only',
        'calibration': cal, 'summary': summary, 'results': records}, indent=2))
    keys = [k for k in records[0] if k != 'confusion_matrix']
    with open(res / 'threshold_calibration_comparison.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(records)
    plot(records, ROOT / 'visualization/graphs/threshold_calibration_comparison.png')
    report(cal, records, summary, ROOT / 'reports/threshold_calibration_report.md')
    print(json.dumps(summary, indent=2))
    print(f'done in {time.perf_counter()-t0:.0f}s')


if __name__ == '__main__':
    main()
