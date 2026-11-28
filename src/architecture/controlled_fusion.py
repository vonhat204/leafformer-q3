"""DRAFT Kaggle-only matched fusion controls; runtime validation pending."""
from pathlib import Path
# Locally scoped branch ablation uses this module's helpers.
import torch
import torch.nn as nn
from leafformer_locked_architecture import LeafFormerNanoUltra

MODES=('adaptive_softmax','fixed_equal_average','concatenation')

class ControlledFusionLeafFormer(LeafFormerNanoUltra):
    def __init__(self, fusion_mode='adaptive_softmax', **kwargs):
        if fusion_mode not in MODES: raise ValueError(fusion_mode)
        super().__init__(**kwargs)
        self.fusion_mode=fusion_mode
        if fusion_mode!='adaptive_softmax':
            del self.gate_proj
        if fusion_mode=='concatenation':
            d=self.fused_head.in_features
            n=self.fused_head.out_features
            self.fused_head=nn.Linear(2*d,n)
            nn.init.trunc_normal_(self.fused_head.weight,std=0.02)
            nn.init.zeros_(self.fused_head.bias)

    def _shared_branches(self, images):
        x = self.stem(images)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.se(x)
        (B, C, H, W) = x.shape
        cnn_vec = self.cnn_norm(x.mean(dim=[2, 3]))
        cnn_logits = self.cnn_head(cnn_vec)
        tokens = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self._get_pos_embed(H, W)
        for blk in self.ext_blocks:
            tokens = blk(tokens)
        trans_vec = self.ext_norm(tokens)[:, 0]
        trans_logits = self.trans_head(trans_vec)
        return (cnn_logits, trans_logits, cnn_vec, trans_vec)

    def forward(self, images):
        if self.fusion_mode=='adaptive_softmax':
            return super().forward(images)
        cnn_logits,trans_logits,cnn_vec,trans_vec=self._shared_branches(images)
        if self.fusion_mode=='fixed_equal_average':
            fused_vec=0.5*cnn_vec+0.5*trans_vec
            gate=torch.full((images.shape[0],2),0.5,device=cnn_vec.device,dtype=cnn_vec.dtype)
        else:
            fused_vec=torch.cat([cnn_vec,trans_vec],dim=1)
            gate=None
        return self.fused_head(fused_vec),cnn_logits,trans_logits,fused_vec,gate

def make_model(fusion_mode, seed, **kwargs):
    # Isolate model initialization from shuffle/augmentation RNG state.
    # The same seed gives identical inherited branch weights before a fusion-only change.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=ControlledFusionLeafFormer(fusion_mode=fusion_mode,**kwargs)
    return model
