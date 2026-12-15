"""Official-split PatchCore evaluation, metrics, CSVs, and real-image visual outputs."""
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from torchvision import transforms
from sklearn.metrics import roc_curve,confusion_matrix,accuracy_score
from src.data.mvtec import samples
from src.models.patchcore import checkpoint_load
from src.evaluation.localization_metrics import image_auroc,pixel_auroc,pro_score,binary_metrics

SIZE=256
def _tensor(im): return transforms.Compose([transforms.Resize((SIZE,SIZE)),transforms.ToTensor()])(im.convert('RGB'))
def _mask_path(root,kind,path):
    if kind=='good': return None
    folder=Path(root)/'bottle'/'ground_truth'/kind
    for ext in ('.png','.bmp','.tif'):
        # Official MVTec AD masks use ``<image-stem>_mask`` filenames.
        p=folder/(path.stem+'_mask'+ext)
        if p.is_file(): return p
    raise FileNotFoundError(f'No official ground-truth mask for {path}; searched {folder}/{path.stem}.*')
def _heat_rgb(score):
    import matplotlib
    a=np.asarray(score,dtype=np.float32); lo=float(np.min(a)); hi=float(np.max(a))
    norm=(a-lo)/(hi-lo+1e-8); return (matplotlib.colormaps['jet'](norm)[...,:3]*255).astype('uint8')
def evaluate(root='data/raw/mvtec_ad',checkpoint='models/baseline/bottle/patchcore_bottle.pt',device=None):
    if device is None: device='mps' if torch.backends.mps.is_available() else 'cpu'
    model,state=checkpoint_load(checkpoint,device); calib=state['calibration']
    rows=samples('bottle','test',root); image_labels=[]; image_scores=[]; image_paths=[]; image_kinds=[]; masks=[]; maps=[]; originals=[]
    tf=transforms.Resize((SIZE,SIZE),interpolation=transforms.InterpolationMode.NEAREST)
    for path,label,kind in rows:
        with Image.open(path) as im: orig=im.convert('RGB'); x=_tensor(orig).unsqueeze(0).to(device)
        with torch.inference_mode():
            amap_tensor=model.anomaly_map(x)
            score=float(model.score_from_map(amap_tensor)[0])
            amap=amap_tensor[0,0].float().cpu().numpy()
        if label:
            mp=_mask_path(root,kind,path)
            with Image.open(mp) as mi: mask=np.asarray(tf(mi.convert('L')),dtype=np.uint8)>0
        else: mask=np.zeros((SIZE,SIZE),dtype=bool)
        if mask.shape!=amap.shape: raise ValueError(f'Mask alignment failed for {path}: mask {mask.shape}, map {amap.shape}')
        image_labels.append(label);image_scores.append(score);image_paths.append(path);image_kinds.append(kind);masks.append(mask);maps.append(amap);originals.append(orig)
    if len(set(image_labels))<2: raise ValueError('Official bottle test set must contain good and anomalous images')
    image_threshold=float(calib['image_threshold']); pixel_threshold=float(calib['pixel_threshold'])
    ipred=np.asarray(image_scores)>=image_threshold
    image_summary={'image_level_auroc':image_auroc(image_labels,image_scores),'image_level_accuracy':float(accuracy_score(image_labels,ipred)),**{f'image_level_{k}':v for k,v in binary_metrics(image_labels,image_scores,image_threshold).items()}}
    pixel_summary={'pixel_level_auroc':pixel_auroc(masks,maps),'pixel_level_pro_auc_fpr_0_30':pro_score(masks,maps),'pixel_threshold':pixel_threshold}
    # Pixel threshold calibrated using only the held-out normal calibration split from training.
    flat_gt=np.concatenate([m.ravel() for m in masks]); flat_pred=np.concatenate([(a>=pixel_threshold).ravel() for a in maps])
    from sklearn.metrics import precision_score,recall_score,f1_score
    pixel_summary.update({'pixel_level_precision':float(precision_score(flat_gt,flat_pred,zero_division=0)),'pixel_level_recall':float(recall_score(flat_gt,flat_pred,zero_division=0)),'pixel_level_f1':float(f1_score(flat_gt,flat_pred,zero_division=0))})
    summary={'category':'bottle','model':'PatchCore-ResNet50','test_images':len(rows),'anomalous_images':int(sum(image_labels)),'normal_images':int(len(rows)-sum(image_labels)),'device':str(device),'threshold_source':'99th percentile of held-out normal calibration image scores; 99.5th percentile of calibration normal pixel scores','image_level':image_summary,'pixel_level':pixel_summary,'mAP':'not applicable: anomaly detection, no bounding-box detections'}
    out=Path('experiments/results');out.mkdir(parents=True,exist_ok=True)
    (out/'baseline_metrics.json').write_text(json.dumps(summary,indent=2))
    with (out/'baseline_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['image','defect_category','actual_label','image_anomaly_score','image_threshold','predicted_label','correct']);w.writeheader()
        for p,k,y,s,pred in zip(image_paths,image_kinds,image_labels,image_scores,ipred): w.writerow({'image':str(p),'defect_category':k,'actual_label':int(y),'image_anomaly_score':s,'image_threshold':image_threshold,'predicted_label':int(pred),'correct':int(pred)==int(y)})
    evaluation=[{'level':'image','metric':k,'value':v} for k,v in image_summary.items()]+[{'level':'pixel','metric':k,'value':v} for k,v in pixel_summary.items()]
    with (out/'baseline_evaluation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['level','metric','value']);w.writeheader();w.writerows(evaluation)
    _plots(image_labels,image_scores,masks,maps,image_threshold,image_paths,image_kinds,originals)
    report=['# Baseline PatchCore evaluation','',f"- Test images: {len(rows)} ({sum(image_labels)} anomalous, {len(rows)-sum(image_labels)} normal)",f'- Device: `{device}`','- Thresholds were calibrated from held-out normal training images only.','', '## Image-level anomaly detection','']
    report += [f'- {k}: {v:.6f}' for k,v in image_summary.items()]
    report += ['', '## Pixel-level anomaly localization','']+[f'- {k}: {v:.6f}' for k,v in pixel_summary.items()]
    report += ['', '## Interpretation','','mAP is not reported because this model is an anomaly detector and the dataset evaluation here is image/pixel localization, not bounding-box detection.','']
    Path('reports/baseline_model_report.md').write_text('\n'.join(report))
    print(json.dumps(summary,indent=2));return summary

def _plots(labels,scores,masks,maps,threshold,paths,kinds,originals):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve,confusion_matrix,ConfusionMatrixDisplay
    graph=Path('visualization/graphs'); graph.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    for i,(y,s,title) in enumerate([(labels,scores,'Image-level ROC'),(np.concatenate([m.ravel() for m in masks]),np.concatenate([a.ravel() for a in maps]),'Pixel-level ROC')]):
        fpr,tpr,_=roc_curve(y,s);ax[i].plot(fpr,tpr,color='#16b89a',lw=2);ax[i].plot([0,1],[0,1],'--',color='#85909a');ax[i].set(title=title,xlabel='False positive rate',ylabel='True positive rate');ax[i].grid(alpha=.2)
    fig.tight_layout();fig.savefig(graph/'baseline_roc.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,5));ConfusionMatrixDisplay(confusion_matrix(labels,np.asarray(scores)>=threshold),display_labels=['good','anomaly']).plot(ax=ax,cmap='Blues',colorbar=False);fig.tight_layout();fig.savefig(graph/'baseline_confusion_matrix.png',dpi=180);plt.close(fig)
    root=Path('visualization/baseline_heatmaps');root.mkdir(parents=True,exist_ok=True)
    # At least 15 real official test examples, preferentially balanced between good and defects.
    normal=[i for i,y in enumerate(labels) if y==0]; anomalous=[i for i,y in enumerate(labels) if y==1]
    normal_example=normal[0] if normal else None;anomalous_example=anomalous[0] if anomalous else None
    chosen=[]
    while len(chosen)<min(15,len(labels)) and (normal or anomalous):
        for seq in (normal,anomalous):
            if seq and len(chosen)<min(15,len(labels)): chosen.append(seq.pop(0))
    gallery=[]
    for n,i in enumerate(chosen,1):
        orig=originals[i].resize((256,256)); gt=(np.asarray(masks[i])*255).astype('uint8'); heat=_heat_rgb(maps[i]); overlay=(np.asarray(orig)*.58+heat*.42).clip(0,255).astype('uint8');pred=int(scores[i]>=threshold)
        fig,axs=plt.subplots(1,4,figsize=(13,3.6));axs[0].imshow(orig);axs[0].set_title('Original');axs[1].imshow(gt,cmap='gray',vmin=0,vmax=255);axs[1].set_title('Ground truth mask');axs[2].imshow(heat);axs[2].set_title('Anomaly heatmap');axs[3].imshow(overlay);axs[3].set_title('Localization overlay')
        for a in axs:a.axis('off')
        fig.suptitle(f"{paths[i].name} | score={scores[i]:.4f} | actual={'anomaly' if labels[i] else 'good'} | predicted={'anomaly' if pred else 'good'} | {kinds[i]}")
        fig.tight_layout();filename=root/f'example_{n:02d}.png';fig.savefig(filename,dpi=140);gallery.append(filename);plt.close(fig)
    if gallery:
        from PIL import Image as PILImage
        thumbs=[]
        for p in gallery:
            with PILImage.open(p) as im: thumbs.append(im.convert('RGB').resize((780,216)))
        contact=PILImage.new('RGB',(1560,((len(thumbs)+1)//2)*216),(14,20,28))
        for j,im in enumerate(thumbs):contact.paste(im,((j%2)*780,(j//2)*216))
        contact.save('visualization/graphs/baseline_heatmap_gallery.png')
    if normal_example is not None and anomalous_example is not None:
        ids=[normal_example,anomalous_example]
        fig,axs=plt.subplots(2,4,figsize=(12,6))
        for row,i in enumerate(ids):
            axs[row,0].imshow(originals[i].resize((256,256)));axs[row,0].set_title('Original')
            axs[row,1].imshow(masks[i],cmap='gray',vmin=0,vmax=1);axs[row,1].set_title('Ground truth')
            axs[row,2].imshow(_heat_rgb(maps[i]));axs[row,2].set_title('Predicted heatmap')
            axs[row,3].imshow((np.asarray(originals[i].resize((256,256)))*.58+_heat_rgb(maps[i])*.42).clip(0,255).astype('uint8'));axs[row,3].set_title('Overlay')
            axs[row,0].set_ylabel(f"{'ANOMALY' if labels[i] else 'NORMAL'} · score {scores[i]:.3f}")
        for a in axs.flat:a.axis('off')
        fig.tight_layout();fig.savefig('visualization/graphs/baseline_normal_vs_defective.png',dpi=180);plt.close(fig)
