"""Anomaly-detection metrics: image/pixel AUROC and MVTec-style PRO@FPR<=0.30."""
import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score,precision_score,recall_score,f1_score

def binary_metrics(labels,scores,threshold):
    y=np.asarray(labels,dtype=np.uint8); p=(np.asarray(scores)>=float(threshold)).astype(np.uint8)
    return {'precision':float(precision_score(y,p,zero_division=0)),'recall':float(recall_score(y,p,zero_division=0)),'f1':float(f1_score(y,p,zero_division=0)),'threshold':float(threshold)}

def image_auroc(labels,scores): return float(roc_auc_score(np.asarray(labels),np.asarray(scores)))

def pixel_auroc(masks,maps):
    y=np.concatenate([np.asarray(m).astype(bool).ravel() for m in masks])
    s=np.concatenate([np.asarray(x,dtype=np.float32).ravel() for x in maps])
    if y.min()==y.max(): raise ValueError('Pixel AUROC requires both normal and anomalous pixels')
    return float(roc_auc_score(y,s))

def pro_score(masks,maps,max_fpr=.30,steps=256):
    """Area-normalized PRO curve over FPR [0,max_fpr], averaging components equally."""
    regions=[]; negatives=[]; all_scores=np.concatenate([np.asarray(x,dtype=np.float32).ravel() for x in maps])
    thresholds=np.unique(np.quantile(all_scores,np.linspace(0,1,steps)))
    for mask,score in zip(masks,maps):
        gt=np.asarray(mask).astype(bool); sc=np.asarray(score,dtype=np.float32)
        if gt.shape!=sc.shape: raise ValueError('Ground-truth masks and anomaly maps must have matching dimensions')
        components,n=ndimage.label(gt,structure=np.ones((3,3),dtype=np.uint8))
        negatives.append(sc[~gt])
        regions.extend(np.sort(sc[components==idx]) for idx in range(1,n+1))
    if not regions: raise ValueError('PRO requires at least one anomalous ground-truth region')
    negative_scores=np.sort(np.concatenate(negatives))
    if not len(negative_scores): raise ValueError('PRO requires negative/background pixels to estimate false-positive rate')
    curve=[]
    for t in thresholds:
        fpr=(len(negative_scores)-np.searchsorted(negative_scores,t,side='left'))/len(negative_scores)
        if fpr<=max_fpr:
            overlaps=[(len(r)-np.searchsorted(r,t,side='left'))/len(r) for r in regions]
            curve.append((float(fpr),float(np.mean(overlaps))))
    curve.append((0.0,0.0)); curve.sort()
    xs=np.asarray([p[0] for p in curve]); ys=np.asarray([p[1] for p in curve])
    # Keep maximum PRO at duplicate FPR points, then interpolate to requested endpoint.
    ux=[]; uy=[]
    for x in np.unique(xs): ux.append(x); uy.append(float(np.max(ys[xs==x])))
    if ux[-1]<max_fpr:
        yend=float(np.interp(max_fpr,ux,uy)) if len(ux)>1 else uy[-1]
        ux.append(max_fpr); uy.append(yend)
    return float(np.trapezoid(uy,ux)/max_fpr)
