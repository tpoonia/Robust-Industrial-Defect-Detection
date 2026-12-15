"""Build Model B from clean plus balanced lighting-variant normal features."""
import csv,hashlib,json,random,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader,Subset
from torchvision import transforms
from src.data.mvtec import samples
from src.models.patchcore import ResNetPatchEncoder,PatchMemory
from src.augmentation.augmentation_pipeline import generate
from src.augmentation.lighting_augmentation import apply_lighting
from src.training.train_baseline import choose_device

ROBUST_VARIANTS=['brightness_down','gamma_low','contrast_low','shadow_soft','uneven_illumination','overexposure','underexposure','brightness_gamma','shadow_contrast','exposure_brightness']
class ImageRows(Dataset):
    def __init__(self,rows,size=256,variant=None,seed=0,severity=.4): self.rows=rows;self.variant=variant;self.seed=seed;self.severity=severity;self.tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor()])
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        path=self.rows[i][0]
        with Image.open(path) as im: image=im.convert('RGB')
        if self.variant: image=apply_lighting(image,self.variant,self.severity,self.seed+i)
        return self.tf(image)

def _file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def _features(encoder,loader,device):
    feats=[]
    with torch.inference_mode():
        for x in loader: feats.append(encoder(x.to(device)).permute(0,2,3,1).reshape(-1,1536).cpu())
    return torch.cat(feats)

def fit_robust(category='bottle',root='data/raw/mvtec_ad',baseline='models/baseline/bottle/patchcore_bottle.pt',aug_root='data/augmented/bottle',out='models/robust/bottle',device='auto',seed=42):
    total_started=time.perf_counter()
    from scripts.validate_dataset import validate
    if not validate(Path(root)/category): raise RuntimeError('Dataset validation failed; Model B training stopped.')
    baseline=Path(baseline)
    if not baseline.is_file(): raise FileNotFoundError(f'Model A checkpoint required and missing: {baseline}')
    targetdir=Path(out);checkpoint_path=targetdir/'patchcore_bottle_robust.pt'
    if checkpoint_path.exists(): raise FileExistsError(f'Refusing to overwrite existing robust checkpoint without an explicit backup: {checkpoint_path}')
    baseline_hash=_file_hash(baseline); state=torch.load(baseline,map_location='cpu',weights_only=False)
    cfg_a=state['config']; size=int(cfg_a['image_size']); seed=int(seed);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    dev=choose_device(device);rows=samples(category,'train',root)
    if any(y or kind!='good' for _,y,kind in rows): raise ValueError('Robust memory bank accepts only official train/good images')
    order=list(range(len(rows)));random.Random(seed).shuffle(order);ncal=max(1,int(round(len(rows)*cfg_a['calibration_fraction'])));cal_idx=order[:ncal];fit_idx=order[ncal:]
    # Materialize variants exclusively from the official normal training split.
    generation_started=time.perf_counter();manifest=generate(category,root,aug_root,seed=2026,severity=.4,variants=ROBUST_VARIANTS);generation_seconds=time.perf_counter()-generation_started
    by_source={}
    with Path(manifest).open(newline='') as f:
        for row in csv.DictReader(f): by_source[(Path(row['source']).name,row['variant'])]=Path(row['output'])
    for i in fit_idx:
        for variant in ROBUST_VARIANTS:
            if (rows[i][0].name,variant) not in by_source: raise FileNotFoundError(f'Augmented normal sample missing for source={rows[i][0].name}, transform={variant}')
    encoder=ResNetPatchEncoder(weights=None);encoder.load_state_dict(state['encoder']);encoder.to(dev).eval()
    started=time.perf_counter();base_feats=_features(encoder,DataLoader(Subset(ImageRows(rows,size),fit_idx),batch_size=8,shuffle=False,num_workers=0),dev)
    target=min(int(cfg_a['memory_vectors']),4096);clean_quota=target//2;aug_total=target-clean_quota
    g=torch.Generator().manual_seed(seed);clean_idx=torch.randperm(len(base_feats),generator=g)[:clean_quota];bank_parts=[base_feats[clean_idx]]
    condition_quota=max(1,aug_total//len(ROBUST_VARIANTS));aug_counts={}
    for vnum,variant in enumerate(ROBUST_VARIANTS):
        vrows=[(by_source[(rows[i][0].name,variant)],0,'good') for i in fit_idx]
        feats=_features(encoder,DataLoader(ImageRows(vrows,size),batch_size=8,shuffle=False,num_workers=0),dev)
        take=min(condition_quota,len(feats));idx=torch.randperm(len(feats),generator=torch.Generator().manual_seed(seed+vnum+1))[:take]
        bank_parts.append(feats[idx]);aug_counts[variant]=take
    bank=torch.cat(bank_parts).contiguous(); model=PatchMemory(encoder,bank,size,int(cfg_a.get('patch_grid',16))).to(dev).eval()
    cal_dl=DataLoader(Subset(ImageRows(rows,size),cal_idx),batch_size=8,shuffle=False,num_workers=0);image_scores=[];pixel_scores=[]
    with torch.inference_mode():
        for x in cal_dl:
            x=x.to(dev);amap=model.anomaly_map(x);image_scores.extend(model.score(x).cpu().tolist());pixel_scores.extend(amap.flatten().cpu().tolist())
    image_thr=float(np.quantile(image_scores,.99));pixel_thr=float(np.quantile(pixel_scores,.995))
    cfg={k:v for k,v in cfg_a.items() if k!='training_seconds'}
    cfg.update({'model':'PatchCore-ResNet50','variant':'robust','seed':seed,'device_used':str(dev),'original_training_images':len(rows),'original_fit_images':len(fit_idx),'normal_calibration_images':len(cal_idx),'augmented_variants':ROBUST_VARIANTS,'augmented_images_generated':len(rows)*len(ROBUST_VARIANTS),'augmented_fit_images_used':len(fit_idx)*len(ROBUST_VARIANTS),'augmented_training_samples':len(fit_idx)*len(ROBUST_VARIANTS),'augmented_feature_counts_by_variant':aug_counts,'memory_vectors':len(bank),'clean_memory_vectors':len(bank_parts[0]),'augmented_memory_vectors':len(bank)-len(bank_parts[0]),'augmentation_severity':.4,'augmentation_seed':2026,'augmentation_generation_seconds':generation_seconds,'feature_fit_seconds':time.perf_counter()-started,'baseline_training_seconds':cfg_a.get('training_seconds'),'training_seconds':time.perf_counter()-total_started,'total_training_seconds':time.perf_counter()-total_started,'baseline_checkpoint':str(baseline),'baseline_checkpoint_sha256':baseline_hash,'calibration_image_threshold':image_thr,'calibration_pixel_threshold':pixel_thr})
    targetdir.mkdir(parents=True,exist_ok=True)
    checkpoint={'encoder':{k:v.detach().cpu() for k,v in encoder.state_dict().items()},'memory_bank':bank,'config':cfg,'calibration':{'image_threshold':image_thr,'pixel_threshold':pixel_thr,'image_scores':image_scores,'pixel_score_quantile_value':pixel_thr}}
    torch.save(checkpoint,checkpoint_path);(targetdir/'config.json').write_text(json.dumps(cfg,indent=2));(targetdir/'calibration.json').write_text(json.dumps({k:v for k,v in checkpoint['calibration'].items() if k!='image_scores'},indent=2))
    import yaml
    yaml_path=Path('experiments/configurations/robust_config.yaml');yaml_path.parent.mkdir(parents=True,exist_ok=True);yaml_path.write_text(yaml.safe_dump(cfg,sort_keys=False))
    metadata={'status':'trained','checkpoint':str(checkpoint_path),'config':cfg,'checkpoint_sha256':_file_hash(checkpoint_path)}
    meta=Path('experiments/results/robust_model_metadata.json');meta.parent.mkdir(parents=True,exist_ok=True);meta.write_text(json.dumps(metadata,indent=2))
    if _file_hash(baseline)!=baseline_hash: raise RuntimeError('Baseline checkpoint hash changed unexpectedly')
    print(json.dumps(metadata,indent=2));return checkpoint_path

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--device',default='auto');a=p.parse_args();fit_robust(device=a.device)
