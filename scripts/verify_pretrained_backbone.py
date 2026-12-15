#!/usr/bin/env python3
"""Verify official ResNet-50 V2 weights and extract features from a real train image."""
import hashlib
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import ResNet50_Weights

from scripts.validate_dataset import validate
from src.data.mvtec import samples
from src.models.patchcore import ResNetPatchEncoder


def verify(root='data/raw/mvtec_ad', seed=42):
    weights = ResNet50_Weights.IMAGENET1K_V2
    filename = weights.url.rsplit('/', 1)[-1]
    torch_home = Path(os.environ.get('TORCH_HOME', 'data/cache/torch')).expanduser()
    hub_dir = torch_home / 'hub'
    torch.hub.set_dir(str(hub_dir))
    weight_file = Path(torch.hub.get_dir()) / 'checkpoints' / filename
    if not weight_file.is_file():
        raise FileNotFoundError(
            f'Official pretrained weights are missing: {weight_file}\n'
            f'Download {weights.url} and save it at that exact path.'
        )

    sha256 = hashlib.sha256()
    with weight_file.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha256.update(chunk)
    digest = sha256.hexdigest()
    expected_prefix = filename.rsplit('-', 1)[-1].split('.', 1)[0]
    if not digest.startswith(expected_prefix):
        raise ValueError(
            f'Weight SHA-256 mismatch: got {digest}, expected prefix {expected_prefix}.'
        )

    category_root = Path(root) / 'bottle'
    if not validate(category_root):
        raise RuntimeError('Bottle dataset validation failed; feature extraction stopped.')
    train_rows = samples('bottle', 'train', root)
    image_path = train_rows[0][0]
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    encoder = ResNetPatchEncoder(weights=weights).to(device).eval()
    transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
    with Image.open(image_path) as image:
        tensor = transform(image.convert('RGB')).unsqueeze(0).to(device)
    with torch.inference_mode():
        features = encoder(tensor)
    if features.shape != (1, 1536, 16, 16):
        raise RuntimeError(f'Unexpected PatchCore feature shape: {tuple(features.shape)}')
    if not torch.isfinite(features).all():
        raise RuntimeError('Feature extraction produced nonfinite values.')

    result = {
        'status': 'passed',
        'weights': str(weights),
        'weight_url': weights.url,
        'weight_file': str(weight_file),
        'weight_size_bytes': weight_file.stat().st_size,
        'sha256': digest,
        'sha256_prefix_verified': expected_prefix,
        'sample_image': str(image_path),
        'device': str(device),
        'feature_shape': list(features.shape),
        'feature_values_finite': True,
        'seed': seed,
    }
    output = Path('experiments/results/pretrained_backbone_verification.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='data/raw/mvtec_ad')
    args = parser.parse_args()
    verify(root=args.root)
