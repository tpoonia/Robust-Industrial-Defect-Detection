"""Render a narrated-by-titles 1080p MP4 from measured project outputs only."""
import json
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont

W,H,FPS=1920,1080,24
def font(size):
    for path in ['/System/Library/Fonts/Supplemental/Arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        try:return ImageFont.truetype(path,size)
        except OSError:pass
    return ImageFont.load_default()
def render():
    metrics_path=Path('experiments/results/robustness_comparison.json')
    if not metrics_path.is_file():raise SystemExit('Cannot render final research video: no measured experiments/results/robustness_comparison.json. Train and evaluate both models first.')
    data=json.loads(metrics_path.read_text());rows=data.get('results',[])
    if not rows or not data.get('same_test_files_for_both_models'):raise SystemExit('Comparison output is incomplete or does not verify same held-out test inputs.')
    lookup={(r['model'],r['condition']):r for r in rows};conditions=data['conditions']
    gallery=[Path('visualization/comparisons')/f'localization_{name}.png' for name in ('clean','shadow','combined')]
    gallery=[p for p in gallery if p.is_file()]
    if not gallery:
        gallery=sorted(Path('visualization/robust_heatmaps').glob('*.png'))
    if not gallery:raise SystemExit('No real-image robust heatmap galleries exist; run controlled evaluation first.')
    scenes=[('Robust Industrial Defect Detection','MVTec AD Bottle · normal-only anomaly detection'),('Two comparable models','Frozen ResNet-50 patch features · clean memory vs lighting-balanced memory'),('Lighting is a test condition','Photometric shifts are applied to the same held-out test images'),('Model A / Model B comparison','Measured image AUROC across lighting conditions'),('Localization','Real test samples · official masks · Model B anomaly maps'),('Image and pixel metrics','Separate image detection from pixel localization'),('Observed result','Measured outputs only · no mAP for anomaly detection'),('Practical conclusion','Interpret robustness together with clean-condition performance')]
    out=Path('visualization/simulation_video/research_simulation.mp4');out.parent.mkdir(parents=True,exist_ok=True)
    with imageio.get_writer(out,fps=FPS,codec='libx264',quality=8,macro_block_size=1) as writer:
        for si,(title,subtitle) in enumerate(scenes):
            for frame in range(48):
                t=frame/47;im=Image.new('RGB',(W,H),(8,17,27));d=ImageDraw.Draw(im)
                d.rectangle((0,930,W,H),fill=(15,31,43));d.text((100,70),title,font=font(58),fill=(73,225,197));d.text((105,155),subtitle,font=font(30),fill=(226,237,241))
                if si in (0,1,2):
                    d.rectangle((0,520,W,850),fill=(39,52,64));
                    for x in range(-250+int(t*540),W,340):
                        d.rounded_rectangle((x,530,x+210,755),radius=24,fill=(176,191,198),outline=(73,225,197),width=4)
                    d.line((0,850,W,850),fill=(73,225,197),width=5)
                    if si==2:
                        overlay=Image.new('RGB',(W,H),(82,57,34));im=Image.blend(im,overlay,.28+.23*t)
                elif si==3:
                    cond=conditions[min(len(conditions)-1,int(t*len(conditions)))];d.text((105,230),f'Lighting: {cond}',font=font(36),fill='white')
                    for j,model in enumerate(['baseline','robust']):
                        r=lookup[(model,cond)];y=390+j*170;v=r['image_auroc'];color=(244,167,76) if model=='baseline' else (73,225,197)
                        d.text((110,y),model.upper(),font=font(36),fill=color);d.rounded_rectangle((450,y,450+int(v*1050),y+64),radius=12,fill=color);d.text((1535,y+10),f"{v:.3f}",font=font(34),fill='white')
                elif si==4:
                    p=gallery[min(len(gallery)-1,int(t*len(gallery))) ]
                    with Image.open(p) as src: src=src.convert('RGB');src.thumbnail((1680,700));im.paste(src,((W-src.width)//2,260))
                    d=ImageDraw.Draw(im);d.text((100,875),'Same held-out product, same lighting input · paired Model A and Model B predictions · official mask',font=font(25),fill=(215,228,233))
                elif si in (5,6,7):
                    cond='clean' if si!=6 else conditions[min(len(conditions)-1,int(t*len(conditions)))]
                    if si==5: lines=[('IMAGE AUROC',lookup[('baseline',cond)]['image_auroc'],lookup[('robust',cond)]['image_auroc']),('PIXEL AUROC',lookup[('baseline',cond)]['pixel_auroc'],lookup[('robust',cond)]['pixel_auroc'])]
                    else: lines=[('IMAGE AUROC',lookup[('baseline',cond)]['image_auroc'],lookup[('robust',cond)]['image_auroc']),('PIXEL AUROC',lookup[('baseline',cond)]['pixel_auroc'],lookup[('robust',cond)]['pixel_auroc'])]
                    d.text((110,235),f'Condition: {cond}',font=font(36),fill='white')
                    for j,(name,a,b) in enumerate(lines):
                        y=380+j*200;d.text((110,y),name,font=font(34),fill=(230,238,242));d.text((600,y),f'Model A {a:.3f}',font=font(32),fill=(244,167,76));d.text((1050,y),f'Model B {b:.3f}',font=font(32),fill=(73,225,197))
                    d.text((110,840),'Results are read from the recorded held-out evaluation. No synthetic scores are used.',font=font(26),fill=(193,209,216))
                # Industrial corner label and gentle animated progress rail.
                d.text((W-370,80),'RESEARCH / MVTec AD',font=font(22),fill=(142,162,174));d.rectangle((100,990,int(100+(W-200)*t),1000),fill=(73,225,197))
                writer.append_data(np.asarray(im))
    print(out);return out
if __name__=='__main__':render()
