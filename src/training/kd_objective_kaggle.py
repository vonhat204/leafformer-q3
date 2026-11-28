"""PREPARATION ONLY: additive KD objective. Runtime/gradient tests remain required.

Never import this module on the laptop. Do not replace the released 15-fit trainer.
"""
from pathlib import Path
assert Path('/kaggle/input').is_dir(), 'Kaggle-only module; no local Torch import'
import math
import torch
from torch.nn import functional as F

def objective(supervised_loss, student_main_logits, teacher_main_logits,
              temperature=4.0, coefficient=0.45):
    if not math.isfinite(temperature) or temperature<=0 or not math.isfinite(coefficient) or coefficient<0:
        raise ValueError('Invalid KD constants')
    if supervised_loss.ndim!=0 or not bool(torch.isfinite(supervised_loss)):
        raise ValueError('Supervised loss must be a finite scalar')
    # Exact control path: preserve the parent supervised loss and graph.
    if coefficient==0:
        return supervised_loss, dict(supervised=supervised_loss.detach(),kd_unweighted=None,kd_weighted=None)
    zs=student_main_logits
    zt=teacher_main_logits.detach()
    if zs.ndim!=2 or zs.shape!=zt.shape or zs.shape[1]!=12 or zs.shape[0]==0:
        raise ValueError('Expected matched nonempty N x 12 logits')
    if zs.dtype!=torch.float32 or zt.dtype!=torch.float32 or zs.device!=zt.device:
        raise ValueError('Matched FP32 logits on one device required')
    if not bool(torch.isfinite(zs).all()) or not bool(torch.isfinite(zt).all()):
        raise ValueError('Non-finite logits')
    kd=temperature**2*F.kl_div(F.log_softmax(zs/temperature,dim=1),
                              F.log_softmax(zt/temperature,dim=1),
                              reduction='batchmean',log_target=True)
    total=supervised_loss+coefficient*kd
    if not bool(torch.isfinite(total)):
        raise ValueError('Non-finite combined loss')
    return total,dict(supervised=supervised_loss.detach(),kd_unweighted=kd.detach(),
                     kd_weighted=(coefficient*kd).detach())
