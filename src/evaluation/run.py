import argparse,csv,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_curve,accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
import torch
from torchvision import transforms
from src.data.mvtec import samples
from src.augmentation.lighting import apply
from src.inference.predict import load_model

CONDITIONS=['clean','brightness_10','brightness_25','brightness_50','high_exposure','gamma','shadow','combined']
def evaluate(category,root='data/raw/mvtec_ad',device=None):
    rows=samples(category,'test',root); results=[]; tf=transforms.Compose([transforms.Resize((256,256)),transforms.ToTensor()])
    for variant in ['baseline','robust']:
        cp=Path('models')/variant/category/'best.pt'
        if not cp.exists(): raise FileNotFoundError(f'Missing trained checkpoint {cp}; train both variants first.')
        model,dev=load_model(cp,device)
        for cond in CONDITIONS:
            ys=[]; scores=[]; pred=[]; ms=[]
            for f,label,kind in rows:
                image=Image.open(f).convert('RGB'); degraded=apply(image,cond,seed=17)
                x=tf(degraded).unsqueeze(0).to(dev); start=time.perf_counter()
                with torch.no_grad(): score=torch.nn.functional.l1_loss(model(x),x).item()
                ms.append((time.perf_counter()-start)*1000); ys.append(label); scores.append(score)
            if len(set(ys))<2: raise ValueError('Official test data must contain good and anomalous images for AUROC.')
            precision,recall,thresholds=precision_recall_curve(ys,scores); f1=2*precision*recall/(precision+recall+1e-12); ix=int(np.nanargmax(f1)); threshold=float(thresholds[min(ix,len(thresholds)-1)]) if len(thresholds) else float(np.median(scores)); pred=(np.array(scores)>=threshold).astype(int)
            results.append({'category':category,'model':variant,'condition':cond,'image_auroc':roc_auc_score(ys,scores),'average_precision':average_precision_score(ys,scores),'accuracy':accuracy_score(ys,pred),'precision':precision_score(ys,pred,zero_division=0),'recall':recall_score(ys,pred,zero_division=0),'f1':f1_score(ys,pred,zero_division=0),'mean_inference_ms':float(np.mean(ms)),'n':len(ys),'threshold':threshold,'confusion_matrix':confusion_matrix(ys,pred).tolist()})
    out=Path('experiments/results'); out.mkdir(parents=True,exist_ok=True)
    (out/f'{category}_metrics.json').write_text(json.dumps(results,indent=2))
    with (out/f'{category}_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=[k for k in results[0] if k!='confusion_matrix']); w.writeheader(); w.writerows([{k:v for k,v in r.items() if k!='confusion_matrix'} for r in results])
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--category',required=True);p.add_argument('--root',default='data/raw/mvtec_ad');p.add_argument('--device');a=p.parse_args();print(json.dumps(evaluate(a.category,a.root,a.device),indent=2))
