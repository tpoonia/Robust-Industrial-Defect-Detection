"""Verify this isolated Python environment, PyTorch/vision, MPS and CNN execution."""
import platform
import sys
import importlib

def main():
    print(f'Python: {sys.version.split()[0]} ({platform.machine()})')
    modules={}
    missing=[]
    for name in ('torch','torchvision','numpy','pandas','matplotlib','sklearn','cv2','PIL','tqdm','streamlit'):
        try: modules[name]=importlib.import_module(name)
        except Exception as e: missing.append(f'{name}: {type(e).__name__}: {e}')
    if missing:
        print('Environment is incomplete:')
        for item in missing: print(f'  {item}')
        raise SystemExit(1)
    torch=modules['torch']; torchvision=modules['torchvision']
    from torch import nn
    print('Installed modules:')
    for mod in modules.values():
        print(f'  {mod.__name__}: {getattr(mod,"__version__","available")}')
    mps=bool(torch.backends.mps.is_built() and torch.backends.mps.is_available())
    device=torch.device('mps' if mps else 'cpu')
    print(f'MPS built: {torch.backends.mps.is_built()} | MPS available: {mps} | selected device: {device}')
    x=torch.randn(4,3,32,32,device=device)
    y=(x*2+1).relu()
    model=nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(8,2)).to(device)
    z=model(y)
    if z.shape!=(4,2) or not torch.isfinite(z).all(): raise RuntimeError(f'CNN smoke test failed: output shape={tuple(z.shape)}')
    print(f'Tensor operation: OK; CNN forward: OK, output shape {tuple(z.shape)}')
    print(f'CUDA available (not used): {torch.cuda.is_available()}')

if __name__=='__main__': main()
