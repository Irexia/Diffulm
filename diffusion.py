import numpy as np, torch, torch.nn.functional as F
from model import MASK_ID

def get_batch(data, bs, length, device):
    ix = torch.randint(len(data) - length - 1, (bs,))
    x = torch.stack([torch.from_numpy(data[i:i + length].astype(np.int64)) for i in ix])
    return x.to(device, non_blocking=True)

def q_sample(x0, eps=1e-3):
    b, l = x0.shape
    t = (torch.arange(b, device=x0.device) + torch.rand(b, device=x0.device)) / b   # stratified -> lower variance
    t = t[torch.randperm(b, device=x0.device)].clamp(eps, 1.0)
    mask = torch.rand(b, l, device=x0.device) < t[:, None]
    return torch.where(mask, torch.full_like(x0, MASK_ID), x0), mask, t

def diffusion_loss(model, x0):
    xt, mask, t = q_sample(x0)
    if mask.sum() == 0: return (model(xt).sum() * 0.0)
    logits = model(xt)