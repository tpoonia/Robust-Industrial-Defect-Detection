"""Compact PatchCore-style detector using pretrained ResNet50 patch features."""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

class ResNetPatchEncoder(nn.Module):
    def __init__(self, weights=ResNet50_Weights.IMAGENET1K_V2):
        super().__init__()
        base=resnet50(weights=weights)
        self.conv1=base.conv1; self.bn1=base.bn1; self.relu=base.relu; self.maxpool=base.maxpool
        self.layer1=base.layer1; self.layer2=base.layer2; self.layer3=base.layer3
        for p in self.parameters(): p.requires_grad=False
        self.eval()
        self.mean=(0.485,0.456,0.406); self.std=(0.229,0.224,0.225)
    def forward(self,x):
        x=(x-torch.as_tensor(self.mean,device=x.device,dtype=x.dtype)[None,:,None,None])/torch.as_tensor(self.std,device=x.device,dtype=x.dtype)[None,:,None,None]
        x=self.maxpool(self.relu(self.bn1(self.conv1(x)))); x=self.layer1(x)
        f2=self.layer2(x); f3=self.layer3(f2)
        f3=F.interpolate(f3,size=f2.shape[-2:],mode='bilinear',align_corners=False)
        # Merge adjacent cells into 16x16 patch embeddings for 256px inputs.
        merged=torch.cat([f2,f3],dim=1)
        merged=F.avg_pool2d(merged,kernel_size=2,stride=2)
        return merged

class PatchMemory(nn.Module):
    def __init__(self, encoder, memory_bank, image_size=256, patch_grid=16):
        super().__init__(); self.encoder=encoder; self.image_size=int(image_size); self.patch_grid=int(patch_grid)
        self.register_buffer('memory_bank',memory_bank.contiguous().float())
    @torch.inference_mode()
    def anomaly_map(self,x,query_chunk=256):
        feat=self.encoder(x); b,c,h,w=feat.shape
        q=feat.permute(0,2,3,1).reshape(-1,c).float(); bank=self.memory_bank.float()
        # Chunk pairwise distance to bound peak memory on laptop MPS/CPU.
        nearest=[]
        for start in range(0,q.shape[0],query_chunk):
            part=q[start:start+query_chunk]
            d=torch.cdist(part[None],bank[None]).squeeze(0)
            nearest.append(d.min(dim=1).values)
        score=torch.cat(nearest).reshape(b,1,h,w)
        return F.interpolate(score,size=(self.image_size,self.image_size),mode='bilinear',align_corners=False)
    @torch.inference_mode()
    def score_from_map(self,amap):
        flat=amap.flatten(1)
        k=max(1,int(flat.shape[1]*0.01))
        return flat.topk(k,dim=1).values.mean(dim=1)
    @torch.inference_mode()
    def score(self,x):
        return self.score_from_map(self.anomaly_map(x))

def checkpoint_load(path,device='cpu'):
    state=torch.load(Path(path),map_location=device,weights_only=False)
    enc=ResNetPatchEncoder(weights=None)
    enc.load_state_dict(state['encoder'])
    model=PatchMemory(enc,state['memory_bank'],state['config']['image_size'],state['config']['patch_grid']).to(device).eval()
    return model,state
