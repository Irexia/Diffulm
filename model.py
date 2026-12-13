"""Small transformer used for BOTH the diffusion LM (bidirectional) and the AR baseline (causal)."""
import torch, torch.nn as nn, torch.nn.functional as F
from dataclasses import dataclass

GPT2_VOCAB = 50257          # real GPT-2 tokens: 0..50256
MASK_ID = 50257             # extra [MASK] token used by the diffusion process
PADDED_VOCAB = 50304        # padded to a multiple of 64 for efficient matmuls

SIZES = {  # (n_layer, n_head, n_embd)
    "tiny": (6, 6, 384),     # ~30M params, for debugging / fast ablations
    "small": (8, 8, 512),    # ~45M
    "base": (12, 12, 768),   # ~125M (incl. tied embeddings)
}

@dataclass
class Config:
    vocab_size: int = PADDED_VOCAB
    block_size: int = 256
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    causal: bool = False     # False = diffusion (bidirectional), True = AR baseline

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__(); self.w = nn.Parameter(torch.ones(d)); self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w

def rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.causal = c.n_head, c.causal
        self.qkv = nn.Linear(c.n_embd, 3 * c.n_embd, bias=False)
        self.o = nn.Linear(c.n_embd, c.n_embd, bias=False)
    def forward(self, x, cos, sin):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.o(y.transpose(1, 2).reshape(B, L, D))

class MLP(nn.Module):  # SwiGLU
    def __init__(self, c):
        super().__init__()
        hid = int(8 / 3 * c.n_embd) // 64 * 64
        self.gate = nn.Linear(c.n_embd, hid, bias=False)
        self.up = nn.Linear(c.n_embd, hid, bias=False)
        self.down = nn.Linear(hid, c.n_embd, bias=False)
    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.attn, self.n2, self.mlp = RMSNorm(c.n_embd), Attention(c), RMSNorm(c.n_embd), MLP(c)
    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.mlp(self.n2(x)) 

class Transformer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab_size, c.n_embd)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.norm = RMSNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        dh = c.n_embd // c.n_head
        inv = 1.0 / (10000 ** (torch.arange(0, dh, 2).float() / dh))
        self.register_buffer("inv_freq", inv, persistent=False)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("o.weight") or n.endswith("down.weight"):
                nn.init.normal_(p, 0.0, 0.02 / (2 * c.n_layer) ** 0.5)
    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
    def forward(self, ids):
        L = ids.shape[1]
        t = torch.arange(L, device=ids.device).float()
        f = torch.outer(t, self.inv_freq)
        cos, sin = f.cos().to(torch.bfloat16 if torch.is_autocast_enabled() else torch.float32), \
                   f.sin().to(torch.bfloat16 if torch.is_autocast_enabled() else torch.float32)
        x = self.tok(ids)
        for b in self.blocks:
            x = b(x, cos, sin)
        return self.head(self.norm(x))

def load_model(path, device="cuda"):
    ck = torch.load(path, map_location=device)
    m = Transformer(Config(**ck["cfg"])).to(device)
    m.load_state_dict(ck["model"])
    return m.eval()