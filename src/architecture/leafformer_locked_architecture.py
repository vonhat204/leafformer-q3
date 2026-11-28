"""Exact architecture/preprocessing classes reused from verified work03; Kaggle only."""
import math
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

class LetterboxResize:

    def __init__(self, size=224, fill=0):

        self.size = size; self.fill = fill

    def __call__(self, img):

        w, h = img.size

        scale = self.size / max(w, h)

        nw, nh = int(round(w * scale)), int(round(h * scale))

        img = img.resize((nw, nh), Image.BICUBIC)

        canvas = Image.new('RGB', (self.size, self.size), (self.fill, self.fill, self.fill))

        canvas.paste(img, ((self.size - nw) // 2, (self.size - nh) // 2))

        return canvas



class ConvBNAct(nn.Module):

    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, groups=1, act=True):

        super().__init__()

        if p is None: p = k // 2

        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False)

        self.bn   = nn.BatchNorm2d(out_ch)

        self.act  = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):

        return self.act(self.bn(self.conv(x)))



class InvertedResidual(nn.Module):

    """MBConv with expand_ratio=4 (lighter than original MV2's 6)."""

    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=4):

        super().__init__()

        hidden = in_ch * expand_ratio

        self.use_res = (stride == 1 and in_ch == out_ch)

        self.block = nn.Sequential(

            ConvBNAct(in_ch, hidden, k=1, s=1, p=0),

            ConvBNAct(hidden, hidden, k=3, s=stride, groups=hidden),

            nn.Conv2d(hidden, out_ch, 1, 1, 0, bias=False),

            nn.BatchNorm2d(out_ch),

        )

    def forward(self, x):

        out = self.block(x)

        return x + out if self.use_res else out



class DropPath(nn.Module):

    def __init__(self, drop_prob=0.0):

        super().__init__(); self.p = drop_prob

    def forward(self, x):

        if not self.training or self.p == 0: return x

        keep = 1 - self.p

        rand = torch.rand((x.shape[0],) + (1,)*(x.ndim-1), dtype=x.dtype, device=x.device)

        return x / keep * (rand + keep).floor()



class RMSNorm(nn.Module):

    """Root Mean Square LayerNorm — lighter than LayerNorm (no bias, no mean shift)."""

    def __init__(self, d, eps=1e-6):

        super().__init__()

        self.scale = nn.Parameter(torch.ones(d))

        self.eps   = eps

    def forward(self, x):

        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()

        return x * rms * self.scale



def precompute_freqs_cis(head_dim: int, max_seq: int, base: float = 10000.0, device=None):

    """Rotary positional embeddings (RoPE) — no learned params."""

    half = head_dim // 2

    theta = 1.0 / (base ** (torch.arange(0, half, device=device).float() / half))

    t     = torch.arange(max_seq, device=device).float()

    freqs = torch.outer(t, theta)

    return torch.polar(torch.ones_like(freqs), freqs)



def apply_rope(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor):

    """Apply RoPE to query and key tensors. q/k: [B, H, N, head_dim]."""

    def rotate(x, freqs):

        # x: [B, H, N, D] -> view as complex [B, H, N, D//2]

        x_c = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).float())

        out = x_c * freqs.unsqueeze(0).unsqueeze(0)

        return torch.view_as_real(out).flatten(-2).to(x.dtype)

    return rotate(q, freqs_cis), rotate(k, freqs_cis)



class GQAttention(nn.Module):

    """Grouped-Query Attention (GQA): num_heads query heads, num_kv_heads key/value heads.

    When num_kv_heads == 1 → MQA. When num_kv_heads == num_heads → standard MHA.

    Reduces KV cache and params significantly.

    """

    def __init__(self, d_model, num_heads, num_kv_heads, dropout=0.0, max_seq=256):

        super().__init__()

        assert d_model % num_heads == 0

        assert num_heads % num_kv_heads == 0

        self.num_heads    = num_heads

        self.num_kv_heads = num_kv_heads

        self.n_rep        = num_heads // num_kv_heads   # how many Q heads per KV head

        self.head_dim     = d_model // num_heads



        self.wq  = nn.Linear(d_model, d_model, bias=False)

        self.wk  = nn.Linear(d_model, self.head_dim * num_kv_heads, bias=False)

        self.wv  = nn.Linear(d_model, self.head_dim * num_kv_heads, bias=False)

        self.wo  = nn.Linear(d_model, d_model, bias=False)

        self.drop = nn.Dropout(dropout)



        # RoPE frequencies (not a param, just buffer)

        freqs = precompute_freqs_cis(self.head_dim, max_seq)

        self.register_buffer('freqs_cis', freqs, persistent=False)



    def forward(self, x):

        B, N, D = x.shape

        q = self.wq(x).reshape(B, N, self.num_heads,    self.head_dim).transpose(1, 2)

        k = self.wk(x).reshape(B, N, self.num_kv_heads, self.head_dim).transpose(1, 2)

        v = self.wv(x).reshape(B, N, self.num_kv_heads, self.head_dim).transpose(1, 2)



        # Apply RoPE

        # NOTE: MobileViT stage3 creates 14x14 = 196 tokens.

        # If N is larger than the precomputed buffer, rebuild RoPE dynamically.

        if self.freqs_cis.shape[0] < N or self.freqs_cis.device != x.device:

            freqs = precompute_freqs_cis(self.head_dim, N, device=x.device)

        else:

            freqs = self.freqs_cis[:N].to(x.device)

        q, k  = apply_rope(q, k, freqs)



        # Repeat KV heads to match Q heads (GQA expand)

        if self.n_rep > 1:

            k = k.unsqueeze(2).expand(-1, -1, self.n_rep, -1, -1).reshape(B, self.num_heads, N, self.head_dim)

            v = v.unsqueeze(2).expand(-1, -1, self.n_rep, -1, -1).reshape(B, self.num_heads, N, self.head_dim)



        # Scaled dot-product attention

        scale = math.sqrt(self.head_dim)

        attn  = self.drop((q @ k.transpose(-2, -1)) / scale)

        attn  = F.softmax(attn, dim=-1)

        out   = (attn @ v).transpose(1, 2).reshape(B, N, D)

        return self.wo(out)



class SwiGLU(nn.Module):

    """SwiGLU FFN: out = SiLU(xW1) ⊙ (xW2) · W3  — used in LLaMA/PaLM.

    No bias for efficiency. hidden ≈ d * 8/3 rounded to multiple of 8.

    """

    def __init__(self, d_model, mult=2.67):

        super().__init__()

        hidden = int(d_model * mult)

        hidden = (hidden + 7) // 8 * 8

        self.gate  = nn.Linear(d_model, hidden, bias=False)   # W1

        self.up    = nn.Linear(d_model, hidden, bias=False)   # W2

        self.down  = nn.Linear(hidden,  d_model, bias=False)  # W3



    def forward(self, x):

        return self.down(F.silu(self.gate(x)) * self.up(x))



class LLMBlock(nn.Module):

    """Decoder-style block: RMSNorm + GQA + RMSNorm + SwiGLU + DropPath.

    Mirrors LLaMA architecture adapted for vision tokens.

    """

    def __init__(self, d_model, num_heads, num_kv_heads, swiglu_mult=2.67,

                 drop_path=0.0, dropout=0.0, max_seq=256):

        super().__init__()

        self.norm1    = RMSNorm(d_model)

        self.attn     = GQAttention(d_model, num_heads, num_kv_heads, dropout, max_seq)

        self.norm2    = RMSNorm(d_model)

        self.ffn      = SwiGLU(d_model, swiglu_mult)

        self.dp       = DropPath(drop_path) if drop_path > 0 else nn.Identity()



    def forward(self, x):

        x = x + self.dp(self.attn(self.norm1(x)))

        x = x + self.dp(self.ffn(self.norm2(x)))

        return x



class DepthwiseSE(nn.Module):

    """Lightweight Squeeze-and-Excitation with depthwise conv — replaces heavy CoordinateAttention.

    Params: ~2 * channels (vs CoordAttn's ~channels^2/reduction).

    """

    def __init__(self, channels, reduction=4):

        super().__init__()

        squeezed = max(4, channels // reduction)

        self.se = nn.Sequential(

            nn.AdaptiveAvgPool2d(1),

            nn.Flatten(),

            nn.Linear(channels, squeezed, bias=False),

            nn.SiLU(),

            nn.Linear(squeezed, channels, bias=False),

            nn.Sigmoid(),

        )

    def forward(self, x):

        return x * self.se(x).reshape(x.shape[0], -1, 1, 1)



class MobileViTLLMBlock(nn.Module):

    """MobileViT-style local→global block, but with LLM-style Transformer inside.



    Flow:

      local conv (3x3 + 1x1)  ← extract local features

      → flatten to tokens

      → LLMBlock (GQA + SwiGLU + RMSNorm + RoPE)

      → reshape back to feature map

      → proj + fuse with residual  ← reintegrate spatial structure

    """

    def __init__(self, channels, depth=1, num_heads=4, num_kv_heads=2,

                 swiglu_mult=2.67, dropout=0.0, drop_path=0.0):

        super().__init__()

        max_seq = 14 * 14  # stage3 uses 14x14=196 tokens; no CLS inside MobileViT block



        self.local = nn.Sequential(

            ConvBNAct(channels, channels, k=3, s=1, groups=channels),  # depthwise local

            ConvBNAct(channels, channels, k=1, s=1, p=0),

        )

        self.blocks = nn.ModuleList([

            LLMBlock(channels, num_heads, num_kv_heads, swiglu_mult,

                     drop_path=drop_path, dropout=dropout, max_seq=max_seq)

            for _ in range(depth)

        ])

        self.norm  = RMSNorm(channels)

        self.proj  = ConvBNAct(channels, channels, k=1, s=1, p=0)

        self.fuse  = ConvBNAct(channels * 2, channels, k=3, s=1)



    def forward(self, x):

        res = x

        y   = self.local(x)

        B, D, H, W = y.shape

        tokens = y.flatten(2).transpose(1, 2)     # [B, HW, D]

        for blk in self.blocks:

            tokens = blk(tokens)

        tokens = self.norm(tokens)

        y = tokens.transpose(1, 2).reshape(B, D, H, W)

        y = self.proj(y)

        return self.fuse(torch.cat([res, y], dim=1))



class LeafFormerNanoUltra(nn.Module):

    """

    LeafFormer — scratch, no timm, no pretrained.



    Architecture:

      Stem (stride 2)

      Stage1: 2× InvertedResidual              [112→56]

      Stage2: 2× InvertedResidual              [56→28]

      Stage3: InvRes + MobileViTLLM (depth=1)  [28→14]

      Stage4: InvRes + MobileViTLLM (depth=2)  [14→7]

      DepthwiseSE (lightweight channel attention)



      External LLM head (n_ext_layers × LLMBlock, GQA+SwiGLU+RMSNorm+RoPE):

        CLS token + learned positional embeddings + LLMBlocks

        → trans_vec (CLS output)



      CNN branch: GAP → linear → cnn_vec



      Fusion: image-dependent two-way softmax gate (512 weights)

      Three prediction heads: cnn_logits, trans_logits, fused_logits

    """

    def __init__(self, num_classes=12,

                 widths=(24, 48, 64, 96, 128),

                 n_heads=4, n_kv_heads=2,

                 n_ext_layers=2, mvit_depth=(1, 2),

                 swiglu_mult=2.67,

                 dropout=0.15, drop_path=0.05):

        super().__init__()

        w0, w1, w2, w3, w4 = widths

        d = w4  # d_model == final stage channels (no projection needed!)

        max_seq = 7 * 7 + 1



        # ── CNN backbone ────────────────────────────────────────────────────────

        self.stem   = ConvBNAct(3, w0, k=3, s=2)                         # 112×112

        self.stage1 = nn.Sequential(

            InvertedResidual(w0, w1, stride=2),

            InvertedResidual(w1, w1, stride=1),

        )                                                                  # 56×56

        self.stage2 = nn.Sequential(

            InvertedResidual(w1, w2, stride=2),

            InvertedResidual(w2, w2, stride=1),

        )                                                                  # 28×28

        self.stage3 = nn.Sequential(

            InvertedResidual(w2, w3, stride=2),

            MobileViTLLMBlock(w3, depth=mvit_depth[0],

                              num_heads=n_heads, num_kv_heads=n_kv_heads,

                              swiglu_mult=swiglu_mult, dropout=dropout, drop_path=drop_path),

        )                                                                  # 14×14

        self.stage4 = nn.Sequential(

            InvertedResidual(w3, w4, stride=2),

            MobileViTLLMBlock(w4, depth=mvit_depth[1],

                              num_heads=n_heads, num_kv_heads=n_kv_heads,

                              swiglu_mult=swiglu_mult, dropout=dropout, drop_path=drop_path),

        )                                                                  # 7×7

        self.se = DepthwiseSE(w4, reduction=4)



        # ── CNN branch head ─────────────────────────────────────────────────────

        self.cnn_norm  = nn.LayerNorm(d)

        self.cnn_head  = nn.Linear(d, num_classes)



        # ── External LLM-style Transformer head ─────────────────────────────────

        # No projection needed: d_model == w4 already

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))

        self.pos_embed = nn.Parameter(torch.zeros(1, 7*7 + 1, d))

        nn.init.trunc_normal_(self.cls_token, std=0.02)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)



        dpr = torch.linspace(0, drop_path, n_ext_layers).tolist()

        self.ext_blocks = nn.ModuleList([

            LLMBlock(d, n_heads, n_kv_heads, swiglu_mult,

                     drop_path=dpr[i], dropout=dropout, max_seq=max_seq)

            for i in range(n_ext_layers)

        ])

        self.ext_norm  = RMSNorm(d)

        self.trans_head = nn.Linear(d, num_classes)



        # ── Lightweight scalar fusion gate ───────────────────────────────────────

        # gate: [B, 2] softmax → w_cnn, w_trans

        # Linear(2*d, 2, bias=False): 4*d = 512 weights when d=128

        self.gate_proj  = nn.Linear(d * 2, 2, bias=False)

        self.fused_head = nn.Linear(d, num_classes)



        self._init_weights()



    def _init_weights(self):

        for m in self.modules():

            if isinstance(m, nn.Linear):

                nn.init.trunc_normal_(m.weight, std=0.02)

                if m.bias is not None: nn.init.zeros_(m.bias)

            elif isinstance(m, (nn.Conv2d,)):

                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')



    def _get_pos_embed(self, H, W):

        n = H * W

        if n == self.pos_embed.shape[1] - 1:

            return self.pos_embed

        cls   = self.pos_embed[:, :1]

        patch = self.pos_embed[:, 1:]

        D, S  = patch.shape[-1], int(math.sqrt(patch.shape[1]))

        patch = patch.reshape(1, S, S, D).permute(0, 3, 1, 2)

        patch = F.interpolate(patch, size=(H, W), mode='bicubic', align_corners=False)

        patch = patch.permute(0, 2, 3, 1).reshape(1, n, D)

        return torch.cat([cls, patch], dim=1)



    def forward(self, images):

        # ── CNN backbone ────────────────────────────────────────────────────────

        x = self.stem(images)

        x = self.stage1(x)

        x = self.stage2(x)

        x = self.stage3(x)

        x = self.stage4(x)

        x = self.se(x)                                # [B, w4, H, W]



        B, C, H, W = x.shape



        # ── CNN branch ──────────────────────────────────────────────────────────

        cnn_vec    = self.cnn_norm(x.mean(dim=[2, 3]))  # GAP

        cnn_logits = self.cnn_head(cnn_vec)



        # ── External LLM Transformer head ───────────────────────────────────────

        tokens = x.permute(0, 2, 3, 1).reshape(B, H*W, C)     # [B, HW, C]

        cls    = self.cls_token.expand(B, -1, -1)

        tokens = torch.cat([cls, tokens], dim=1)               # [B, HW+1, C]

        tokens = tokens + self._get_pos_embed(H, W)



        for blk in self.ext_blocks:

            tokens = blk(tokens)

        trans_vec    = self.ext_norm(tokens)[:, 0]             # CLS token

        trans_logits = self.trans_head(trans_vec)



        # ── Scalar gate fusion ───────────────────────────────────────────────────

        gate       = self.gate_proj(torch.cat([cnn_vec, trans_vec], dim=1))  # [B, 2]

        gate       = F.softmax(gate, dim=1)

        fused_vec  = gate[:, 0:1] * cnn_vec + gate[:, 1:2] * trans_vec

        fused_logits = self.fused_head(fused_vec)



        return fused_logits, cnn_logits, trans_logits, fused_vec, gate



