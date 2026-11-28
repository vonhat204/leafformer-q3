"""Kaggle-only components for the prespecified controlled comparison. No trainer entrypoint."""
from pathlib import Path
# Locally scoped branch ablation uses this module's helpers.
import hashlib
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_large, efficientnet_v2_s
from controlled_fusion import MODES, make_model
from branch_ablation import BRANCH_MODES, make_branch
from leafformer_locked_architecture import LetterboxResize

ALL_MODELS=MODES+BRANCH_MODES+('mobilenet_v3_large','efficientnet_v2_s')

def new_model(name,seed):
    if name in BRANCH_MODES:return make_branch(name,seed)
    if name in MODES:return make_model(name,seed,num_classes=12)
    if name not in ALL_MODELS:raise ValueError(name)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return {'mobilenet_v3_large':mobilenet_v3_large,'efficientnet_v2_s':efficientnet_v2_s}[name](weights=None,num_classes=12)

def supervised_loss(output,labels,name):
    if name in MODES:
        return (F.cross_entropy(output[0],labels,label_smoothing=.1)
                +.15*(F.cross_entropy(output[1],labels,label_smoothing=.1)
                      +F.cross_entropy(output[2],labels,label_smoothing=.1)))
    if name not in ALL_MODELS:raise ValueError(name)
    return F.cross_entropy(output,labels,label_smoothing=.1)

def augmentation_plan(sha256,seed,epoch):
    key=hashlib.sha256(f'LeafFormerControlledR1|{seed}|{epoch}|{sha256}'.encode()).digest()
    return dict(hflip=bool(key[0]&1),vflip=bool(key[1]&1),quarter_turns=key[2]%4)

def prepare_image(image,sha256,seed=42,epoch=0,training=False):
    # EXIF correction is explicit; no auto color enhancement, crop, segmentation or ICC conversion.
    img=LetterboxResize(224,0)(ImageOps.exif_transpose(image).convert('RGB'))
    if training:
        p=augmentation_plan(sha256,seed,epoch)
        if p['hflip']:img=img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if p['vflip']:img=img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        k=p['quarter_turns']
        if k:img=img.transpose({1:Image.Transpose.ROTATE_90,2:Image.Transpose.ROTATE_180,3:Image.Transpose.ROTATE_270}[k])
    a=np.asarray(img,dtype=np.float32)/np.float32(255.)
    a=(a-np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32)
    return torch.from_numpy(a.transpose(2,0,1).copy())

def make_optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=.0003,betas=(.9,.999),eps=1e-8,weight_decay=.0001,amsgrad=False,foreach=False,fused=False)

def make_scheduler(optimizer):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=60,eta_min=1e-6)
