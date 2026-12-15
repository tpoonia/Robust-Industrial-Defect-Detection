"""Render an animated MP4 from measured evaluation CSVs; never fabricates results."""
import csv
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont

def render():
    files=sorted(Path('experiments/results').glob('*_metrics.csv'))
    if not files: raise SystemExit('No evaluation CSV exists. Train and evaluate models before rendering a results video.')
    rows=[]
    for f in files: rows.extend(list(csv.DictReader(f.open())))
    W,H=1920,1080; output=Path('visualization/simulation_video/research_simulation.mp4');output.parent.mkdir(parents=True,exist_ok=True)
    try: font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',34)
    except OSError:
        try: font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',34)
        except OSError: font=ImageFont.load_default()
    with imageio.get_writer(output,fps=24,codec='libx264',quality=8) as writer:
        scenes=[('Robust Industrial Defect Detection','Lighting changes challenge factory inspection'),('Controlled evaluation','Same held-out images across illumination conditions'),('Measured image AUROC',None),('Research result',None)]
        for si,(title,sub) in enumerate(scenes):
            for frame in range(72):
                t=frame/71; im=Image.new('RGB',(W,H),(9,18,28)); d=ImageDraw.Draw(im)
                d.rectangle((0,820,W,1080),fill=(15,31,43)); d.text((100,90),title,font=font,fill=(80,220,200))
                if si<2:
                    # Smooth moving conveyor and product silhouettes.
                    d.rectangle((0,550,W,840),fill=(42,53,65));
                    for x in range(-220+int(t*420),W,300):
                        d.rounded_rectangle((x,600,x+180,770),radius=20,fill=(190,206,211),outline=(80,220,200),width=3)
                    d.line((0,840,W,840),fill=(80,220,200),width=4)
                    d.text((100,190),sub,font=font,fill='white')
                    if si==1: im=Image.blend(im,Image.new('RGB',(W,H),(65,52,36)),t*.38)
                else:
                    conds=['clean','brightness_10','brightness_25','brightness_50','high_exposure','gamma','shadow','combined']
                    cond=conds[min(7,int(t*8))]
                    subset=[r for r in rows if r['condition']==cond]; d.text((100,190),f'Condition: {cond}',font=font,fill='white')
                    for j,r in enumerate(subset):
                        y=310+j*210; val=float(r['image_auroc']); col=(70,220,190) if r['model']=='robust' else (230,160,70)
                        d.text((100,y),r['model'].upper(),font=font,fill=col);d.rectangle((440,y+8,440+int(val*1000),y+62),fill=col);d.text((1480,y),f'AUROC {val:.3f}',font=font,fill='white')
                    try: small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',24)
                    except OSError:
                        try: small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',24)
                        except OSError: small=ImageFont.load_default()
                    d.text((100,930),'Results loaded from experiment CSV. Anomaly detection uses image AUROC; mAP is not applicable.',font=small,fill=(180,197,205))
                writer.append_data(np.asarray(im))
    return output
if __name__=='__main__': print(render())
