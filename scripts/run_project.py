#!/usr/bin/env python3
"""Run the verified PatchCore Bottle pipeline in scientific order."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.validate_dataset import validate
from scripts.verify_pretrained_backbone import verify as verify_pretrained
from src.training.train_baseline import fit as fit_baseline
from src.evaluation.evaluate_baseline import evaluate as evaluate_baseline
from src.training.train_robust import fit_robust
from scripts.verify_robust import verify
from src.evaluation.compare_models import compare
from scripts.generate_comparison_visualizations import generate as generate_comparisons
from scripts.render_research_video import render as render_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--category', default='bottle', choices=['bottle'])
    parser.add_argument('--root', default='data/raw/mvtec_ad')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'mps'])
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    category_root = Path(args.root) / args.category
    if not validate(category_root):
        raise SystemExit('Dataset validation failed; no training started.')
    verify_pretrained(args.root)
    baseline = Path('models/baseline/bottle/patchcore_bottle.pt')
    if baseline.exists():
        print(f'Reusing existing Model A checkpoint without overwriting it: {baseline}')
    else:
        baseline = fit_baseline(args.category, args.root, device=args.device, seed=args.seed)
    if not Path('experiments/results/baseline_metrics.json').exists():
        evaluate_baseline(args.root, baseline, None if args.device == 'auto' else args.device)

    robust = Path('models/robust/bottle/patchcore_bottle_robust.pt')
    if robust.exists():
        print(f'Reusing existing Model B checkpoint without overwriting it: {robust}')
    else:
        robust = fit_robust(args.category, args.root, baseline=baseline, device=args.device, seed=args.seed)
    if not Path('experiments/results/robust_inference_verification.json').exists():
        verify(args.root, robust)

    comparison_path = Path('experiments/results/robustness_comparison.json')
    expected_conditions = ['clean','brightness_10','brightness_25','brightness_50','brightness_up','overexposure','underexposure','gamma_variation','contrast_low','shadow','uneven_illumination','combined']
    comparison_valid = False
    if comparison_path.exists():
        comparison_valid = json.loads(comparison_path.read_text()).get('conditions') == expected_conditions
    if not comparison_valid:
        compare(args.root, baseline=baseline, robust=robust, seed=args.seed)
    if not Path('experiments/results/qualitative_comparison_manifest.json').exists():
        generate_comparisons(args.root, baseline, robust, seed=310)
    if not Path('visualization/simulation_video/research_simulation.mp4').exists():
        render_video()


if __name__ == '__main__':
    main()
