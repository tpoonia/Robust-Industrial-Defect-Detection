import torch
from torch import nn

class ConvAE(nn.Module):
    """Small convolutional autoencoder; anomaly score is mean pixel reconstruction error."""
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.BatchNorm2d(32),nn.ReLU(True),nn.Conv2d(32,64,4,2,1),nn.BatchNorm2d(64),nn.ReLU(True),nn.Conv2d(64,128,4,2,1),nn.BatchNorm2d(128),nn.ReLU(True),nn.Conv2d(128,256,4,2,1),nn.ReLU(True))
        self.decoder=nn.Sequential(nn.ConvTranspose2d(256,128,4,2,1),nn.BatchNorm2d(128),nn.ReLU(True),nn.ConvTranspose2d(128,64,4,2,1),nn.BatchNorm2d(64),nn.ReLU(True),nn.ConvTranspose2d(64,32,4,2,1),nn.BatchNorm2d(32),nn.ReLU(True),nn.ConvTranspose2d(32,3,4,2,1),nn.Sigmoid())
    def forward(self,x): return self.decoder(self.encoder(x))
