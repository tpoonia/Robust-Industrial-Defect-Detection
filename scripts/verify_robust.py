"""Small repeatability check on real official test images; no synthetic score output."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from src.data.mvtec import samples
from src.models.patchcore import checkpoint_load
from src.augmentation.lighting_augmentation import apply_lighting

def verify(root='data/raw/mvtec_ad',checkpoint='models/robust/bottle/patchcore_bottle_robust.pt',n=3):
    cp=Path(checkpoint)
    if not cp.is_file():raise FileNotFoundError(f'Robust checkpoint missing: {cp}')
    rows=samples('bottle','test',root)[:n]
    if not rows:raise ValueError('No real official test images found')
    dev='mps' if torch.backends.mps.is_available() else 'cpu';model,state=checkpoint_load(cp,dev);tf=transforms.Compose([transforms.Resize((256,256)),transforms.ToTensor()]);checks=[]
    for path,label,kind in rows:
        for condition in ['clean','brightness_down','shadow_soft','overexposure']:
            with Image.open(path) as im: transformed=apply_lighting(im,condition,.4,2026)
            x=tf(transformed).unsqueeze(0).to(dev)
            with torch.inference_mode():score1=float(model.score(x)[0]);map1=model.anomaly_map(x).cpu().numpy();score2=float(model.score(x)[0]);map2=model.anomaly_map(x).cpu().numpy()
            if map1.shape!=(1,1,256,256):raise RuntimeError(f'Unexpected anomaly map shape: {map1.shape}')
            if not np.isfinite(map1).all() or not np.isfinite(score1):raise RuntimeError('Inference produced nonfinite output')
            if abs(score1-score2)>1e-7 or not np.allclose(map1,map2,atol=1e-6):raise RuntimeError('Repeated prediction was not reproducible')
            checks.append({'image':str(path),'actual_label':label,'condition':condition,'score':score1,'map_shape':list(map1.shape),'reproducible':True})
    result={'status':'passed','device':dev,'num_images':len(rows),'num_inference_cases':len(checks),'checkpoint':str(cp),'cases':checks}
    out=Path('experiments/results/robust_inference_verification.json');out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));return result
if __name__=='__main__':verify()
