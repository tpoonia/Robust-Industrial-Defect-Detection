"""Fit normal-only PatchCore memory and calibrate thresholds on held-out good images."""
import json,random,time
import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader,Subset
from torchvision import transforms
from torchvision.models import ResNet50_Weights
from src.data.mvtec import samples
from src.models.patchcore import ResNetPatchEncoder,PatchMemory

CONFIG={'seed':42,'image_size':256,'batch_size':8,'calibration_fraction':0.15,'max_memory_patches':4096,'device':'auto','backbone':'ResNet50_Weights.IMAGENET1K_V2','patch_grid':16}

class GoodImages(Dataset):
    def __init__(self,rows,size=256): self.rows=rows; self.tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor()])
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        path=self.rows[i][0]
        with Image.open(path) as im: return self.tf(im.convert('RGB'))

def choose_device(request='auto'):
    if request!='auto':
        if request=='mps' and not torch.backends.mps.is_available(): raise RuntimeError('MPS requested but unavailable in this PyTorch/macOS environment')
        return torch.device(request)
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def fit(category='bottle',root='data/raw/mvtec_ad',out='models/baseline/bottle',device='auto',seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.backends.mps.is_available(): torch.mps.manual_seed(seed)
    dev=choose_device(device)
    from scripts.validate_dataset import validate
    if not validate(Path(root)/category): raise RuntimeError('Dataset validation failed; see reports/dataset_validation_report.md. Training stopped.')
    target=Path(out);checkpoint_path=target/'patchcore_bottle.pt'
    if checkpoint_path.exists(): raise FileExistsError(f'Refusing to overwrite existing baseline checkpoint without an explicit backup: {checkpoint_path}')
    rows=samples(category,'train',root)
    if any(label for _,label,_ in rows): raise ValueError('PatchCore training accepts only official train/good images')
    if len(rows)<2: raise ValueError('Need at least two official normal training images for memory/calibration split')
    order=list(range(len(rows))); random.Random(seed).shuffle(order)
    ncal=max(1,int(round(len(rows)*CONFIG['calibration_fraction']))); cal_idx=order[:ncal]; fit_idx=order[ncal:]
    tfdata=GoodImages(rows,CONFIG['image_size']); fit_dl=DataLoader(Subset(tfdata,fit_idx),batch_size=CONFIG['batch_size'],shuffle=False,num_workers=0)
    cal_dl=DataLoader(Subset(tfdata,cal_idx),batch_size=CONFIG['batch_size'],shuffle=False,num_workers=0)
    # Keep the torchvision checkpoint cache inside a writable, reproducible
    # project path by default. TORCH_HOME remains available for user overrides.
    torch_home=Path(os.environ.get('TORCH_HOME','data/cache/torch')).expanduser()
    torch.hub.set_dir(str(torch_home/'hub'))
    encoder=ResNetPatchEncoder(weights=ResNet50_Weights.IMAGENET1K_V2).to(dev).eval()
    feats=[]; started=time.perf_counter()
    with torch.inference_mode():
        for x in fit_dl: feats.append(encoder(x.to(dev)).permute(0,2,3,1).reshape(-1,encoder.layer3[-1].conv3.out_channels+encoder.layer2[-1].conv3.out_channels).cpu())
    all_features=torch.cat(feats)
    # Deterministic random coreset selection bounds laptop memory and inference cost.
    g=torch.Generator().manual_seed(seed); count=min(CONFIG['max_memory_patches'],all_features.shape[0]); idx=torch.randperm(all_features.shape[0],generator=g)[:count]
    bank=all_features[idx].contiguous()
    model=PatchMemory(encoder,bank,CONFIG['image_size'],CONFIG['patch_grid']).to(dev).eval()
    image_scores=[]; pixel_scores=[]
    with torch.inference_mode():
        for x in cal_dl:
            amap=model.anomaly_map(x.to(dev)); image_scores.extend(model.score(x.to(dev)).cpu().tolist())
            pixel_scores.extend(amap.flatten().cpu().tolist())
    # Fixed false-positive operating points estimated only from held-out normal calibration images.
    image_threshold=float(np.quantile(image_scores,.99)); pixel_threshold=float(np.quantile(pixel_scores,.995))
    cfg={**CONFIG,'category':category,'seed':seed,'device_used':str(dev),'train_images_for_memory':len(fit_idx),'normal_calibration_images':len(cal_idx),'memory_vectors':len(bank),'feature_dimension':bank.shape[1],'image_threshold_quantile':.99,'pixel_threshold_quantile':.995,'pretrained_weights':CONFIG['backbone'],'training_seconds':time.perf_counter()-started}
    target.mkdir(parents=True,exist_ok=True)
    checkpoint={'encoder':{k:v.detach().cpu() for k,v in encoder.state_dict().items()},'memory_bank':bank,'config':cfg,'calibration':{'image_threshold':image_threshold,'pixel_threshold':pixel_threshold,'image_scores':image_scores,'pixel_score_quantile_value':pixel_threshold}}
    torch.save(checkpoint,checkpoint_path)
    (target/'config.json').write_text(json.dumps(cfg,indent=2))
    (target/'calibration.json').write_text(json.dumps({k:v for k,v in checkpoint['calibration'].items() if k!='image_scores'},indent=2))
    print(json.dumps({'checkpoint':str(checkpoint_path),'config':cfg,'thresholds':{'image':image_threshold,'pixel':pixel_threshold}},indent=2))
    return checkpoint_path

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--category',default='bottle');p.add_argument('--root',default='data/raw/mvtec_ad');p.add_argument('--device',default='auto');p.add_argument('--seed',type=int,default=42);a=p.parse_args();fit(a.category,a.root,device=a.device,seed=a.seed)
