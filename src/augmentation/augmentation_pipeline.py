"""Materialize reproducible lighting variants from official normal training files only."""
import csv,json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw
from src.data.mvtec import samples
from src.augmentation.lighting_augmentation import apply_lighting

DEFAULT_VARIANTS=['brightness_down','brightness_up','gamma_low','gamma_high','contrast_low','contrast_high','shadow_soft','uneven_illumination','overexposure','underexposure','brightness_gamma','shadow_contrast']
def generate(category='bottle',root='data/raw/mvtec_ad',out='data/augmented/bottle',seed=2026,severity=.4,variants=None,max_images=None):
    rows=samples(category,'train',root)
    if any(label!=0 or kind!='good' for _,label,kind in rows): raise ValueError('Augmentation may only use official train/good images')
    variants=list(variants or DEFAULT_VARIANTS); target=Path(out);target.mkdir(parents=True,exist_ok=True);manifest=[]; examples=[]
    selected=rows[:max_images] if max_images else rows
    for path,label,kind in selected:
        with Image.open(path) as im: original=im.convert('RGB')
        for variant in variants:
            stable=int(hashlib.sha256(f'{seed}:{path.name}:{variant}'.encode()).hexdigest()[:8],16)
            aug=apply_lighting(original,variant,severity,stable); dest=target/variant/(path.stem+'.png');dest.parent.mkdir(parents=True,exist_ok=True);aug.save(dest)
            manifest.append({'source':str(path),'source_split':'train/good','variant':variant,'seed':stable,'severity':severity,'output':str(dest),'width':aug.width,'height':aug.height,'label_preserved':True})
            if len(examples)<len(variants): examples.append((variant,original.copy(),aug.copy()))
    manifest_path=target/'manifest.csv'
    with manifest_path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0]) if manifest else ['source','source_split','variant','seed','severity','output','width','height','label_preserved']);w.writeheader();w.writerows(manifest)
    config={'category':category,'seed':seed,'severity':severity,'variants':variants,'source':'official train/good only','original_images':len(selected),'generated_images':len(manifest)}
    (target/'augmentation_config.json').write_text(json.dumps(config,indent=2))
    if examples: _gallery(examples,Path('visualization/augmentation_gallery')/f'{category}_lighting_grid.png')
    print(json.dumps(config,indent=2));return manifest_path

def _gallery(items,path):
    cell=(400,330);canvas=Image.new('RGB',(cell[0]*2,cell[1]*len(items)),(16,27,38));d=ImageDraw.Draw(canvas)
    for i,(name,orig,aug) in enumerate(items):
        for j,im in enumerate((orig,aug)):
            thumb=im.copy();thumb.thumbnail((380,285));x=j*cell[0]+10;y=i*cell[1]+35
            canvas.paste(thumb,(x,y));d.text((x,y-22),('Original' if j==0 else name),fill='white')
    path.parent.mkdir(parents=True,exist_ok=True);canvas.save(path)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--category',default='bottle');p.add_argument('--root',default='data/raw/mvtec_ad');p.add_argument('--seed',type=int,default=2026);p.add_argument('--severity',type=float,default=.4);a=p.parse_args();generate(a.category,a.root,seed=a.seed,severity=a.severity)
