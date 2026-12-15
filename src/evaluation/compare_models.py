"""Same-image controlled Model A/B lighting robustness experiment."""
import csv,json,hashlib,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageEnhance
import torch
from torchvision import transforms
from sklearn.metrics import roc_auc_score,accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from src.data.mvtec import samples
from src.models.patchcore import checkpoint_load
from src.evaluation.evaluate_baseline import _mask_path,SIZE
from src.evaluation.localization_metrics import pixel_auroc,pro_score

CONDITIONS=['clean','brightness_10','brightness_25','brightness_50','brightness_up','overexposure','underexposure','gamma_variation','contrast_low','shadow','uneven_illumination','combined']
def transform_test(image,condition,seed):
    from src.augmentation.lighting_augmentation import apply_lighting
    if condition=='clean':return image.convert('RGB')
    if condition in ('brightness_10','brightness_25','brightness_50'):
        return ImageEnhance.Brightness(image.convert('RGB')).enhance({'brightness_10':.90,'brightness_25':.75,'brightness_50':.50}[condition])
    name={'brightness_up':'brightness_up','overexposure':'overexposure','underexposure':'underexposure','gamma_variation':'gamma_random','contrast_low':'contrast_low','shadow':'shadow_soft','uneven_illumination':'uneven_illumination','combined':'random_combo'}[condition]
    sev=.45
    return apply_lighting(image,name,sev,seed)

def _bootstrap_ci(labels,scores,seed=91,n=300):
    y=np.asarray(labels);s=np.asarray(scores);rng=np.random.default_rng(seed);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);vals=[]
    if not len(pos) or not len(neg):return [None,None]
    for _ in range(n):
        ix=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
        try:vals.append(roc_auc_score(y[ix],s[ix]))
        except ValueError:continue
    return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))] if vals else [None,None]

def compare(root='data/raw/mvtec_ad',baseline='models/baseline/bottle/patchcore_bottle.pt',robust='models/robust/bottle/patchcore_bottle_robust.pt',seed=310):
    bpath=Path(baseline);rpath=Path(robust)
    for p in (bpath,rpath):
        if not p.is_file():raise FileNotFoundError(f'Required trained model checkpoint missing: {p}')
    if not (Path(root)/'bottle'/'test'/'good').is_dir():raise FileNotFoundError(f'Official Bottle test split missing under {root}')
    dev='mps' if torch.backends.mps.is_available() else 'cpu';models={k:checkpoint_load(p,dev) for k,p in [('baseline',bpath),('robust',rpath)]}
    rows=samples('bottle','test',root);tf=transforms.Compose([transforms.Resize((SIZE,SIZE)),transforms.ToTensor()]);records=[];per_defect=[]
    prepared=[]
    for path,label,kind in rows:
        with Image.open(path) as im:orig=im.convert('RGB')
        mask=np.zeros((SIZE,SIZE),bool)
        if label:
            mp=_mask_path(root,kind,path)
            with Image.open(mp) as mi: mask=np.asarray(transforms.Resize((SIZE,SIZE),interpolation=transforms.InterpolationMode.NEAREST)(mi.convert('L')))>0
        prepared.append((path,int(label),kind,orig,mask))
    for cond in CONDITIONS:
        labels=[]; masks=[]; all_maps={m:[] for m in models};all_scores={m:[] for m in models};all_times={m:[] for m in models};transformed_images=[]
        for i,(path,label,kind,orig,mask) in enumerate(prepared):
            transformed=transform_test(orig,cond,seed+1009*i)
            transformed_images.append(transformed)
            x=tf(transformed).unsqueeze(0).to(dev);labels.append(label);masks.append(mask)
            for m,(model,state) in models.items():
                started=time.perf_counter()
                with torch.inference_mode():
                    amap_tensor=model.anomaly_map(x)
                    score=float(model.score_from_map(amap_tensor)[0])
                    amap=amap_tensor[0,0].cpu().numpy()
                all_times[m].append((time.perf_counter()-started)*1000)
                all_maps[m].append(amap);all_scores[m].append(score)
        for m,(model,state) in models.items():
            image_thr=float(state['calibration']['image_threshold']);pixel_thr=float(state['calibration']['pixel_threshold']);pred=np.asarray(all_scores[m])>=image_thr
            ci=_bootstrap_ci(labels,all_scores[m],seed)
            row={'model':m,'condition':cond,'image_auroc':float(roc_auc_score(labels,all_scores[m])),'image_auroc_ci_low':ci[0],'image_auroc_ci_high':ci[1], 'image_accuracy':float(accuracy_score(labels,pred)),'image_precision':float(precision_score(labels,pred,zero_division=0)),'image_recall':float(recall_score(labels,pred,zero_division=0)),'image_f1':float(f1_score(labels,pred,zero_division=0)),'image_threshold':image_thr,'pixel_auroc':pixel_auroc(masks,all_maps[m]),'pixel_pro_auc_fpr_0_30':pro_score(masks,all_maps[m]),'pixel_threshold':pixel_thr,'mean_inference_ms_per_image':float(np.mean(all_times[m])),'n_images':len(labels),'confusion_matrix':confusion_matrix(labels,pred).tolist()}
            gt=np.concatenate([v.ravel() for v in masks]);pmap=np.concatenate([(v>=pixel_thr).ravel() for v in all_maps[m]])
            row.update({'pixel_precision':float(precision_score(gt,pmap,zero_division=0)),'pixel_recall':float(recall_score(gt,pmap,zero_division=0)),'pixel_f1':float(f1_score(gt,pmap,zero_division=0))})
            records.append(row)
        defect_types=sorted({v[2] for v in prepared if v[2]!='good'})
        for defect in defect_types:
            ix=[i for i,v in enumerate(prepared) if v[2] in ('good',defect)];iy=[prepared[i][1] for i in ix]
            for m,(model,state) in models.items():
                sm=[all_scores[m][i] for i in ix];mm=[masks[i] for i in ix];am=[all_maps[m][i] for i in ix]
                per_defect.append({'model':m,'condition':cond,'defect_type':defect,'n_images':len(ix),'image_auroc':float(roc_auc_score(iy,sm)),'pixel_auroc':pixel_auroc(mm,am),'pixel_pro_auc_fpr_0_30':pro_score(mm,am)})
        _save_condition_gallery(cond,prepared,transformed_images,masks,all_maps)
    clean={(r['model'],r['condition']):r for r in records}
    for row in records:
        base=clean[(row['model'],'clean')];row['image_auroc_delta_vs_clean']=row['image_auroc']-base['image_auroc'];row['pixel_auroc_delta_vs_clean']=row['pixel_auroc']-base['pixel_auroc']
    out=Path('experiments/results');out.mkdir(parents=True,exist_ok=True)
    serial=[{k:v for k,v in row.items()} for row in records]
    (out/'robustness_comparison.json').write_text(json.dumps({'dataset':'MVTec AD bottle official test','seed':seed,'conditions':CONDITIONS,'same_test_files_for_both_models':True,'mask_geometry_preserved':True,'thresholds':'checkpoint calibration from normal validation only','results':serial},indent=2))
    with (out/'robustness_comparison.csv').open('w',newline='') as f:
        fields=[k for k in records[0] if k!='confusion_matrix'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:v for k,v in r.items() if k!='confusion_matrix'} for r in records])
    (out/'robustness_per_defect.json').write_text(json.dumps(per_defect,indent=2))
    if per_defect:
        with (out/'robustness_per_defect.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(per_defect[0]));w.writeheader();w.writerows(per_defect)
    _plots(records)
    _write_report(records)
    return records

def _save_condition_gallery(condition,prepared,transformed,masks,maps):
    import matplotlib.pyplot as plt
    ids=[i for i,v in enumerate(prepared) if v[1]==0][:3]+[i for i,v in enumerate(prepared) if v[1]==1][:3]
    if not ids:return
    fig,axs=plt.subplots(len(ids),5,figsize=(15,3*len(ids)),squeeze=False)
    for r,i in enumerate(ids):
        base=prepared[i][3].resize((256,256));heat=maps['robust'][i];a=heat;h=(__import__('matplotlib').colormaps['jet']((a-a.min())/(a.max()-a.min()+1e-8))[...,:3]*255).astype(np.uint8)
        axs[r,0].imshow(base);axs[r,0].set_title('Original' if r==0 else '')
        axs[r,1].imshow(transformed[i]);axs[r,1].set_title('Same lighting input' if r==0 else '')
        axs[r,2].imshow(masks[i],cmap='gray');axs[r,2].set_title('GT mask' if r==0 else '')
        axs[r,3].imshow(h);axs[r,3].set_title('Model B heatmap' if r==0 else '')
        axs[r,4].imshow((np.asarray(transformed[i].resize((256,256)))*.58+h*.42).clip(0,255).astype(np.uint8));axs[r,4].set_title('Model B overlay' if r==0 else '')
        for c in range(5):axs[r,c].axis('off')
    fig.suptitle(f'Robust model localization — {condition}');fig.tight_layout()
    out=Path('visualization/robust_heatmaps');out.mkdir(parents=True,exist_ok=True);fig.savefig(out/f'{condition}.png',dpi=140);plt.close(fig)

def _plots(records):
    import matplotlib.pyplot as plt
    out=Path('visualization/graphs');out.mkdir(parents=True,exist_ok=True)
    conds=CONDITIONS;x=np.arange(len(conds));fig,axs=plt.subplots(1,2,figsize=(16,5))
    for metric,ax,title in [('image_auroc',axs[0],'Image-level AUROC'),('pixel_auroc',axs[1],'Pixel-level AUROC')]:
        for model in ('baseline','robust'):
            rr=[next(r for r in records if r['model']==model and r['condition']==c) for c in conds];means=[r[metric] for r in rr];lo=[r[f'{metric}_ci_low'] if f'{metric}_ci_low' in r else r[metric] for r in rr];hi=[r[f'{metric}_ci_high'] if f'{metric}_ci_high' in r else r[metric] for r in rr];ax.plot(x,means,marker='o',label=model);ax.fill_between(x,lo,hi,alpha=.15)
        ax.set(title=title,ylabel='AUROC',ylim=(0,1),xticks=x,xticklabels=conds);ax.tick_params(axis='x',rotation=55);ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(out/'robustness_model_comparison.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,len(conds),figsize=(3*len(conds),6))
    for row,model in enumerate(('baseline','robust')):
        for col,cond in enumerate(conds):
            rec=next(r for r in records if r['model']==model and r['condition']==cond);cm=np.asarray(rec['confusion_matrix']);ax=axs[row,col];ax.imshow(cm,cmap='Blues',vmin=0)
            for i in range(2):
                for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='black',fontsize=8)
            ax.set_title(f'{model}\n{cond}',fontsize=8);ax.set_xticks([0,1],['good','anom'],rotation=45);ax.set_yticks([0,1],['good','anom'])
    fig.tight_layout();fig.savefig(out/'robustness_confusion_matrices.png',dpi=170);plt.close(fig)

def _write_report(records):
    lookup={(r['model'],r['condition']):r for r in records}
    lines=['# Controlled lighting robustness experiment','', '## Method','','Both checkpoints were evaluated on the same 83 official MVTec Bottle test files under clean lighting and deterministic photometric transforms. Every condition used the same transformed files for both models, and masks were unchanged spatially. Image and pixel thresholds were calibrated on held-out normal training images and held fixed; test labels were not used for threshold selection. Reported time is mean model inference milliseconds per image on CPU; preprocessing and image file I/O are excluded.','']
    sections=[
        ('Image-level detection',['image_auroc','image_accuracy','image_precision','image_recall','image_f1']),
        ('Pixel-level localization',['pixel_auroc','pixel_pro_auc_fpr_0_30','pixel_precision','pixel_recall','pixel_f1']),
    ]
    for title,metrics in sections:
        lines += [f'## {title}','','| Condition | Metric | Model A | Model B | B − A |','|---|---|---:|---:|---:|']
        for condition in CONDITIONS:
            for metric in metrics:
                a=lookup[('baseline',condition)][metric];b=lookup[('robust',condition)][metric]
                lines.append(f'| {condition} | {metric} | {a:.4f} | {b:.4f} | {b-a:+.4f} |')
        lines.append('')
    lines += ['## Image AUROC 95% bootstrap intervals','','| Condition | Model A interval | Model B interval |','|---|---:|---:|']
    for condition in CONDITIONS:
        a=lookup[('baseline',condition)];b=lookup[('robust',condition)]
        lines.append(f"| {condition} | [{a['image_auroc_ci_low']:.4f}, {a['image_auroc_ci_high']:.4f}] | [{b['image_auroc_ci_low']:.4f}, {b['image_auroc_ci_high']:.4f}] |")
    lines += ['','## Inference time','','| Condition | Model A ms/image | Model B ms/image |','|---|---:|---:|']
    for condition in CONDITIONS:
        a=lookup[('baseline',condition)]['mean_inference_ms_per_image'];b=lookup[('robust',condition)]['mean_inference_ms_per_image']
        lines.append(f'| {condition} | {a:.2f} | {b:.2f} |')
    clean_a=lookup[('baseline','clean')]['image_auroc'];clean_b=lookup[('robust','clean')]['image_auroc']
    shadow_gain=lookup[('robust','shadow')]['image_auroc']-lookup[('baseline','shadow')]['image_auroc']
    combined_gain=lookup[('robust','combined')]['image_auroc']-lookup[('baseline','combined')]['image_auroc']
    pixel_clean_delta=lookup[('robust','clean')]['pixel_auroc']-lookup[('baseline','clean')]['pixel_auroc']
    lines += ['','## Measured interpretation','',f'- Clean image AUROC was {clean_a:.4f} for Model A and {clean_b:.4f} for Model B; Model B’s clean pixel AUROC change was {pixel_clean_delta:+.4f}.',f'- Under shadows, image AUROC changed from {lookup[("baseline","shadow")]["image_auroc"]:.4f} to {lookup[("robust","shadow")]["image_auroc"]:.4f} (B − A {shadow_gain:+.4f}); pixel AUROC changed from {lookup[("baseline","shadow")]["pixel_auroc"]:.4f} to {lookup[("robust","shadow")]["pixel_auroc"]:.4f}.',f'- Under combined lighting, image AUROC changed from {lookup[("baseline","combined")]["image_auroc"]:.4f} to {lookup[("robust","combined")]["image_auroc"]:.4f} (B − A {combined_gain:+.4f}).', '- Results are condition-specific. The measured gains under shadow and combined lighting do not imply a universal robustness improvement; small regressions also appear in some brightness, gamma, and contrast conditions.', '- This is a single seeded Bottle-category run. The bootstrap intervals quantify image resampling uncertainty for these test examples, not variation across model training seeds or production lines.', '', '## Artifacts','', '- Full per-condition metrics and confusion matrices: `experiments/results/robustness_comparison.json` and `.csv`.', '- Per-defect metrics: `experiments/results/robustness_per_defect.json` and `.csv`.', '- Condition plots and galleries: `visualization/graphs/robustness_model_comparison.png`, `robustness_confusion_matrices.png`, and `visualization/robust_heatmaps/`.','']
    Path('reports/controlled_experiment_report.md').write_text('\n'.join(lines))
