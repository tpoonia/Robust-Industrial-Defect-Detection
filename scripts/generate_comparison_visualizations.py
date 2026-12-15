#!/usr/bin/env python3
"""Create paired real-image A/B localization panels from saved checkpoints."""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.data.mvtec import samples
from src.evaluation.compare_models import transform_test
from src.evaluation.evaluate_baseline import _mask_path
from src.models.patchcore import checkpoint_load


def _selected_rows(root):
    rows = samples('bottle', 'test', root)
    selection = []
    normal = [i for i, row in enumerate(rows) if row[2] == 'good']
    selection.extend(normal[i] for i in (0, len(normal) // 2, len(normal) - 1))
    for defect in ('broken_large', 'broken_small', 'contamination'):
        selection.append(next(i for i, row in enumerate(rows) if row[2] == defect))
    return rows, selection


def generate(root='data/raw/mvtec_ad', baseline='models/baseline/bottle/patchcore_bottle.pt',
             robust='models/robust/bottle/patchcore_bottle_robust.pt', seed=310):
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    models = {
        'Model A': checkpoint_load(baseline, device),
        'Model B': checkpoint_load(robust, device),
    }
    rows, selected = _selected_rows(root)
    tf = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
    manifest = []

    for condition in ('clean', 'shadow', 'combined'):
        records = []
        for i in selected:
            path, label, category = rows[i]
            with Image.open(path) as source:
                original = source.convert('RGB')
            transformed = transform_test(original, condition, seed + 1009 * i)
            if label:
                mask_path = _mask_path(root, category, path)
                with Image.open(mask_path) as image:
                    mask = np.asarray(
                        transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.NEAREST)(image.convert('L'))
                    ) > 0
            else:
                mask = np.zeros((256, 256), dtype=bool)
            x = tf(transformed).unsqueeze(0).to(device)
            outputs = {}
            for model_name, (model, state) in models.items():
                with torch.inference_mode():
                    anomaly = model.anomaly_map(x)[0, 0].float().cpu().numpy()
                    score = float(model.score_from_map(torch.from_numpy(anomaly)[None, None])[0])
                threshold = float(state['calibration']['image_threshold'])
                outputs[model_name] = {
                    'map': anomaly,
                    'score': score,
                    'threshold': threshold,
                    'prediction': int(score >= threshold),
                }
            records.append((path, int(label), category, original, transformed, mask, outputs))

        vmax = float(np.quantile(np.concatenate([v[6][m]['map'].ravel() for v in records for m in models]), .995))
        vmax = max(vmax, 1e-8)
        fig, axes = plt.subplots(len(records), 7, figsize=(23, 3.2 * len(records)), squeeze=False)
        headers = ['Original', f'Evaluation input: {condition}', 'Ground truth', 'Model A heatmap', 'Model B heatmap', 'Model A overlay', 'Model B overlay']
        for col, header in enumerate(headers):
            axes[0, col].set_title(header, fontsize=11, fontweight='bold')
        for row_index, (path, label, category, original, transformed, mask, outputs) in enumerate(records):
            source = np.asarray(original.resize((256, 256)))
            input_rgb = np.asarray(transformed.resize((256, 256)))
            axes[row_index, 0].imshow(source)
            axes[row_index, 1].imshow(input_rgb)
            axes[row_index, 2].imshow(mask, cmap='gray', vmin=0, vmax=1)
            for col, model_name in ((3, 'Model A'), (4, 'Model B')):
                heat = matplotlib.colormaps['jet'](np.clip(outputs[model_name]['map'] / vmax, 0, 1))[..., :3]
                axes[row_index, col].imshow(heat, vmin=0, vmax=1)
                overlay = np.clip(input_rgb * .55 + heat * 255 * .45, 0, 255).astype(np.uint8)
                overlay_col = 5 if model_name == 'Model A' else 6
                axes[row_index, overlay_col].imshow(overlay)
                pred = 'ANOMALY' if outputs[model_name]['prediction'] else 'GOOD'
                axes[row_index, overlay_col].set_title(
                    f"{model_name} · {pred}\nscore {outputs[model_name]['score']:.3f} / threshold {outputs[model_name]['threshold']:.3f}",
                    fontsize=9,
                )
            axes[row_index, 0].set_ylabel(f"{category}\nactual {'ANOMALY' if label else 'GOOD'}", fontsize=9)
            for ax in axes[row_index]:
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(f'Paired PatchCore localization · {condition} · shared heatmap scale', fontsize=16)
        fig.tight_layout(rect=(0, 0, 1, .98))
        out = Path('visualization/comparisons')
        out.mkdir(parents=True, exist_ok=True)
        output = out / f'localization_{condition}.png'
        fig.savefig(output, dpi=160, bbox_inches='tight')
        plt.close(fig)
        manifest.append({'condition': condition, 'file': str(output), 'examples': len(records), 'shared_heatmap_vmin': 0.0, 'shared_heatmap_vmax': vmax})

    result = {'status': 'passed', 'device': device, 'models': list(models), 'same_selected_test_images': True, 'seed': seed, 'visualizations': manifest}
    path = Path('experiments/results/qualitative_comparison_manifest.json')
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    generate()
