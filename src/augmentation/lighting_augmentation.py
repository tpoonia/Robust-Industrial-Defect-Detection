"""Deterministic, label-preserving factory illumination transforms (PIL RGB in/out)."""
import random
import numpy as np
from PIL import Image,ImageEnhance,ImageFilter

CONDITIONS=('clean','brightness_down','brightness_up','brightness_10','brightness_25','brightness_50','exposure','gamma_low','gamma_high','gamma_random','gamma','contrast_low','contrast_high','contrast_random','contrast','shadow_directional','shadow_soft','shadow','uneven_illumination','overexposure','high_exposure','highlight_clipping','underexposure','brightness_gamma','shadow_contrast','exposure_brightness','combined','random_combo')

def apply_lighting(image,condition='brightness_down',severity=.35,seed=0):
    if condition not in CONDITIONS: raise ValueError(f'Unknown condition {condition!r}; choose one of {CONDITIONS}')
    if not 0<=severity<=1: raise ValueError('severity must be in [0, 1]')
    rng=random.Random(int(seed));im=image.convert('RGB');s=float(severity)
    if condition=='clean':out=im
    elif condition in ('brightness_10','brightness_25','brightness_50'):
        out=ImageEnhance.Brightness(im).enhance({'brightness_10':.9,'brightness_25':.75,'brightness_50':.5}[condition])
    elif condition=='high_exposure':out=_exposure(im,1+1.2*s)
    elif condition=='gamma':return apply_lighting(im,'gamma_random',severity,seed)
    elif condition=='shadow':return apply_lighting(im,'shadow_soft',severity,seed)
    elif condition=='contrast':return apply_lighting(im,'contrast_low',severity,seed)
    elif condition=='combined':return apply_lighting(im,'random_combo',severity,seed)
    elif condition=='brightness_down': out=ImageEnhance.Brightness(im).enhance(1-.65*s)
    elif condition=='brightness_up': out=ImageEnhance.Brightness(im).enhance(1+.55*s)
    elif condition=='exposure': out=_exposure(im,2**((s-.5)*2.0))
    elif condition in ('gamma_low','gamma_high','gamma_random'):
        gamma={'gamma_low':.65+.3*(1-s),'gamma_high':1.15+.9*s}.get(condition,rng.uniform(.55,2.0))
        if condition=='gamma_random': gamma=rng.uniform(.65,1.7)
        lut=[min(255,round(255*(v/255)**gamma)) for v in range(256)];out=im.point(lut*3)
    elif condition in ('contrast_low','contrast_high','contrast_random'):
        factor={'contrast_low':1-.55*s,'contrast_high':1+.8*s}.get(condition,rng.uniform(.55,1.8));out=ImageEnhance.Contrast(im).enhance(factor)
    elif condition in ('shadow_directional','shadow_soft','shadow_contrast','random_combo'):
        if condition=='random_combo':
            condition=rng.choice(['brightness_gamma','shadow_contrast','exposure_brightness','overexposure','underexposure','uneven_illumination'])
            return apply_lighting(im,condition,severity,rng.randrange(2**31))
        out=_shadow(im,s,rng,soft=(condition=='shadow_soft' or condition=='shadow_contrast'))
        if condition=='shadow_contrast': out=ImageEnhance.Contrast(out).enhance(1+.35*s)
    elif condition=='uneven_illumination': out=_illumination(im,s,rng)
    elif condition=='overexposure': out=_exposure(im,1+1.2*s)
    elif condition=='highlight_clipping':
        a=np.asarray(im,dtype=np.float32)*(1+1.7*s);out=Image.fromarray(np.clip(a,0,255).astype('uint8'))
    elif condition=='underexposure': out=_exposure(im,max(.18,1-.82*s))
    elif condition=='brightness_gamma':
        b=ImageEnhance.Brightness(im).enhance(1-.35*s);gamma=.8+.65*s
        lut=[min(255,round(255*(v/255)**gamma)) for v in range(256)];out=b.point(lut*3)
    elif condition=='exposure_brightness': out=_exposure(ImageEnhance.Brightness(im).enhance(1-.25*s),1+.65*s)
    else: raise AssertionError(condition)
    if out.mode!='RGB': out=out.convert('RGB')
    if out.size!=image.size: raise RuntimeError('Photometric augmentation unexpectedly changed image dimensions')
    return out

def _exposure(im,factor): return Image.fromarray(np.clip(np.asarray(im,dtype=np.float32)*factor,0,255).astype('uint8'))

def _shadow(im,severity,rng,soft):
    w,h=im.size; yy,xx=np.mgrid[0:h,0:w]; angle=rng.uniform(0,np.pi);cx=rng.uniform(.15,.85)*w;cy=rng.uniform(.15,.85)*h
    signed=(xx-cx)*np.cos(angle)+(yy-cy)*np.sin(angle); width=max(2,min(w,h)*rng.uniform(.12,.32)); mask=np.clip((signed/width)+.5,0,1)
    if soft:
        layer=Image.fromarray((mask*255).astype('uint8')).filter(ImageFilter.GaussianBlur(radius=max(1,min(w,h)*.04)))
        mask=np.asarray(layer,dtype=np.float32)/255
    darkness=.35+.45*severity; gain=1-darkness*(1-mask)
    return Image.fromarray(np.clip(np.asarray(im,dtype=np.float32)*gain[...,None],0,255).astype('uint8'))

def _illumination(im,severity,rng):
    w,h=im.size; yy,xx=np.mgrid[0:h,0:w]; angle=rng.uniform(0,np.pi);gradient=(xx*np.cos(angle)+yy*np.sin(angle))/(w+h)
    field=1+severity*.7*(gradient-gradient.mean())
    return Image.fromarray(np.clip(np.asarray(im,dtype=np.float32)*field[...,None],0,255).astype('uint8'))
