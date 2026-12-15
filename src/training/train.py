import argparse, random, json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader,random_split
from torchvision import transforms
from src.data.mvtec import samples
from src.augmentation.lighting import random_training
from src.models.autoencoder import ConvAE

class NormalImages(Dataset):
    def __init__(self, rows, robust=False, size=256): self.rows=rows; self.robust=robust; self.tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor()])
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        f,_,_=self.rows[i]; im=Image.open(f).convert('RGB')
        if self.robust: im=random_training(im,random)
        return self.tf(im)

def run(category,variant,root='data/raw/mvtec_ad',epochs=40,batch=16,device=None,seed=123):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device=device or ('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    rows=samples(category,'train',root); ds=NormalImages(rows,variant=='robust')
    nval=max(1,int(len(ds)*.15)); train,val=random_split(ds,[len(ds)-nval,nval],generator=torch.Generator().manual_seed(seed))
    # Validation is always clean to monitor the same target distribution.
    vds=NormalImages(rows,False); val=torch.utils.data.Subset(vds,val.indices)
    dl=DataLoader(train,batch_size=batch,shuffle=True,num_workers=0); vl=DataLoader(val,batch_size=batch,shuffle=False,num_workers=0)
    model=ConvAE().to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3,factor=.5)
    out=Path('models')/variant/category; out.mkdir(parents=True,exist_ok=True); ckpt=out/'best.pt'; best=float('inf'); patience=8; stale=0; history=[]
    if ckpt.exists():
        state=torch.load(ckpt,map_location=device,weights_only=False); model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); best=state['best_val']; print('Resuming existing best checkpoint')
    for ep in range(epochs):
        model.train(); losses=[]
        for x in dl:
            x=x.to(device); opt.zero_grad(); loss=torch.nn.functional.l1_loss(model(x),x); loss.backward(); opt.step(); losses.append(loss.item())
        model.eval(); vals=[]
        with torch.no_grad():
            for x in vl:
                x=x.to(device); vals.append(torch.nn.functional.l1_loss(model(x),x).item())
        tr=float(np.mean(losses)); va=float(np.mean(vals)); scheduler.step(va); history.append({'epoch':ep+1,'train_loss':tr,'val_loss':va}); print(f'{category} {variant} epoch {ep+1}: train={tr:.5f} val={va:.5f}')
        if va<best:
            best=va; stale=0; torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'best_val':best,'category':category,'variant':variant,'seed':seed,'image_size':256},ckpt)
        else: stale+=1
        if stale>=patience: break
    (out/'history.json').write_text(json.dumps(history,indent=2)); return ckpt

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--category',required=True); p.add_argument('--variant',choices=['baseline','robust'],required=True); p.add_argument('--root',default='data/raw/mvtec_ad'); p.add_argument('--epochs',type=int,default=40); p.add_argument('--device'); a=p.parse_args(); run(a.category,a.variant,a.root,a.epochs,device=a.device)
