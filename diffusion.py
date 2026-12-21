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
    ce = F.cross_entropy(logits[mask].float(), x0[mask], reduction="none")
    w = (1.0 / t)[:, None].expand_as(x0)[mask]
    return (ce * w).sum() / x0.numel()

def ar_loss(model, x):
    logits = model(x[:, :-1])
    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))

def compute_loss(model, batch, mode):
    return ar_loss(model, batch) if mode == "ar" else diffusion_loss(model, batch)

@torch.no_grad()
def evaluate(model, data, mode, bs, block, iters, device="cuda"):
    model.eval(); out = []
    for _ in range(iters):
        batch = get_batch(data, bs, block + (1 if mode == "ar" else 0), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(compute_loss(model, batch, mode).item())
    model.train()
    return float(np.mean(out))   # nats/token (ELBO bound for diffusion, exact NLL for AR)