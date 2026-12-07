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