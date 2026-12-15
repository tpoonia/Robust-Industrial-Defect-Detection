from pathlib import Path
import torch
from src.models.patchcore import checkpoint_load
from src.augmentation.lighting_augmentation import apply_lighting

def checkpoint_for(model_name):
    if model_name=='baseline':return Path('models/baseline/bottle/patchcore_bottle.pt')
    return Path('models/robust/bottle/patchcore_bottle_robust.pt')

def load_detector(path):
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    return checkpoint_load(path,device),device

def run_inspection(image,detector,device,condition='clean',seed=17,severity=.4):
    from torchvision import transforms
    transformed=apply_lighting(image,condition,severity,seed)
    x=transforms.Compose([transforms.Resize((256,256)),transforms.ToTensor()])(transformed).unsqueeze(0).to(device)
    model,state=detector
    with torch.inference_mode():
        amap_tensor=model.anomaly_map(x)
        score=float(model.score_from_map(amap_tensor)[0])
        amap=amap_tensor[0,0].cpu()
    image_threshold=float(state['calibration']['image_threshold'])
    pixel_threshold=float(state['calibration']['pixel_threshold'])
    anomaly_map=amap.numpy()
    return {'image':transformed,'anomaly_map':anomaly_map,'score':score,'threshold':image_threshold,'pixel_threshold':pixel_threshold,'anomalous_pixel_fraction':float((anomaly_map>=pixel_threshold).mean()),'predicted_label':int(score>=image_threshold)}
