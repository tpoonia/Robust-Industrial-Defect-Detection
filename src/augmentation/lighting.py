"""Label-preserving photometric lighting transforms."""
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageDraw, ImageFilter

def apply(image, condition='clean', severity=0.25, seed=None):
    rng=random.Random(seed); im=image.convert('RGB'); s=float(np.clip(severity,0,1))
    if condition=='clean': return im
    if condition in ('brightness_10','brightness_25','brightness_50'):
        return ImageEnhance.Brightness(im).enhance({'brightness_10':.9,'brightness_25':.75,'brightness_50':.5}[condition])
    if condition=='low_light': return ImageEnhance.Brightness(im).enhance(1-.8*s)
    if condition=='high_exposure':
        im=ImageEnhance.Brightness(im).enhance(1+1.3*s)
        return Image.fromarray(np.asarray(im).clip(0,255).astype('uint8'))
    if condition=='gamma':
        gamma=.55+1.4*s if seed is None else rng.choice([.6,1.5])
        lut=[min(255,int(255*(v/255)**gamma)) for v in range(256)]
        return im.point(lut*3)
    if condition=='contrast': return ImageEnhance.Contrast(im).enhance(.5+1.2*s)
    if condition in ('shadow','combined','random'):
        a=np.asarray(im).astype(np.float32)
        h,w=a.shape[:2]; yy,xx=np.mgrid[:h,:w]
        if condition=='random':
            mode=rng.choice(['low_light','high_exposure','gamma','contrast','shadow','combined'])
            return apply(im,mode,severity,rng.randrange(2**31))
        if condition in ('shadow','combined'):
            cx=rng.uniform(.15,.85)*w; cy=rng.uniform(.15,.85)*h
            angle=rng.uniform(0,np.pi); d=(xx-cx)*np.cos(angle)+(yy-cy)*np.sin(angle)
            mask=np.clip((d/(min(h,w)*.35)+.5),0,1)
            a*=1-(.35+.5*s)*(1-mask[...,None])
        # Smooth spatial illumination gradient.
        if condition=='combined':
            grad=1-.35*s*(xx/max(w,1))+.12*s*np.sin(yy/max(h,1)*np.pi)
            a*=grad[...,None]
            a=np.clip(a*(1+.8*s),0,255)
        return Image.fromarray(np.clip(a,0,255).astype('uint8'))
    raise ValueError(f'Unknown lighting condition: {condition}')

def random_training(image, rng):
    return apply(image,'random',rng.uniform(.15,.8),rng.randrange(2**31))
