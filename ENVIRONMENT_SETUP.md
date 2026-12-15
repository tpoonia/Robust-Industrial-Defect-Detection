# Environment setup and verified runtime

## Current runtime

- Python 3.12.15, arm64; PyTorch 2.15.0; torchvision 0.29.2.
- NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, Pillow 12.3.0, OpenCV 4.14.0, Matplotlib 3.11.2, pandas 3.1.0, PyYAML 6.0.3, Streamlit 1.66.1, imageio 2.38.1.
- Tensor operation and CNN forward pass succeeded. MPS is built but unavailable at runtime, so the trainer selects CPU. CUDA is unavailable.
- The existing 8 tests passed with `python -m unittest discover -s tests -v`.

The virtual environment is `.venv`. Recreate it with Python 3.12 and install the requirements file if needed:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_environment.py
```

The official torchvision ResNet-50 V2 file is cached at `data/cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth`. Its full SHA-256 was verified and actual feature extraction from Bottle `train/good` passed. Set `TORCH_HOME` to another writable path if desired. Both models have completed training and evaluation.

Streamlit AppTest verified baseline and comparison inference, uploaded-image inference, the augmentation lab, lighting and conveyor speed controls, next-bottle, pause, and reset without app exceptions. Starting its local web server is not permitted by this execution sandbox (`PermissionError` while binding a socket); launch it in a normal local terminal with:

```sh
streamlit run dashboard/app.py
```
