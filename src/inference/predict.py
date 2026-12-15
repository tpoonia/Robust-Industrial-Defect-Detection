from PIL import Image
import torch
from torchvision import transforms
from src.models.autoencoder import ConvAE

def load_model(checkpoint,device=None):
    device=device or ('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    state=torch.load(checkpoint,map_location=device,weights_only=False); model=ConvAE().to(device); model.load_state_dict(state['model']); model.eval()
    return model,device

def predict(image,model,device):
    tf=transforms.Compose([transforms.Resize((256,256)),transforms.ToTensor()]); x=tf(image.convert('RGB')).unsqueeze(0).to(device)
    with torch.no_grad(): recon=model(x); score=torch.nn.functional.l1_loss(recon,x).item()
    return {'anomaly_score':score,'reconstruction':transforms.ToPILImage()(recon[0].cpu())}
