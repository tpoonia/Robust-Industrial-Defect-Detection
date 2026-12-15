"""MVTec AD split discovery. Never derives training defects from test data."""
from pathlib import Path
from PIL import Image

CATEGORIES = ['bottle','cable','capsule','carpet','grid','hazelnut','leather','metal_nut','pill','screw','tile','toothbrush','transistor','wood','zipper']

def root_dir(root='data/raw/mvtec_ad'):
    p=Path(root)
    if not p.exists(): raise FileNotFoundError(f'MVTec AD not found at {p}. Download and unpack the official dataset; see README.md.')
    return p

def categories(root='data/raw/mvtec_ad'):
    p=root_dir(root)
    found=sorted(x.name for x in p.iterdir() if x.is_dir() and (x/'train'/'good').is_dir())
    if not found: raise ValueError(f'No MVTec categories found in {p}; expected <category>/train/good and test/good.')
    return found

def samples(category, split, root='data/raw/mvtec_ad'):
    base=root_dir(root)/category/split
    if not base.is_dir(): raise FileNotFoundError(f'Missing split: {base}')
    result=[]
    for sub in sorted(x for x in base.iterdir() if x.is_dir()):
        label=int(sub.name!='good') if split=='test' else 0
        for f in sorted(sub.iterdir()):
            if f.suffix.lower() in ('.png','.jpg','.jpeg','.bmp'):
                try:
                    with Image.open(f) as im: im.verify()
                except Exception as e: raise ValueError(f'Invalid image {f}: {e}')
                result.append((f,label,sub.name))
    if not result: raise ValueError(f'No images found under {base}')
    if split=='train' and any(label for _,label,_ in result): raise ValueError('Official MVTec train split should contain only good images')
    return result
