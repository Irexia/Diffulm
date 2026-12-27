import argparse, math, os, time, numpy as np, torch
from dataclasses import asdict
from model import Config, Transformer, SIZES
from diffusion import get_batch, compute_loss, evaluate

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["diffusion", "ar"], default="diffusion")
p.add_argument("--size", choices=list(SIZES), default="small")
p.add_argument("--data", default="data")
p.add_argument("--block", type=int, default=256)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--accum", type=int, default=4)
p.add_argument("--lr", type=float, default=6e-4)
p.add_argument("--iters", type=int, default=50000)
p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--compile", action="store_true")
p.add_argument("--resume", action="store_true")
p.add_argument("--out", default="runs/diff_small")
a = p.parse_args()

dev = "cuda"  # ROCm builds of PyTorch expose the AMD GPU as "cuda"
torch.manual_seed(0); os.makedirs(a.out, exist_ok=True)
train = np.memmap(f"{a.data}/train.bin", dtype=np.uint16, mode="r")
val = np.memmap(f"{a.data}/val.bin", dtype=np.uint16, mode="r")
nl, nh, ne = SIZES[a.size]
cfg = Config(block_size=a.block, n_layer=nl, n_head=nh, n_embd=ne, causal=(a.mode == "ar"))
raw = Transformer(cfg).to(dev)
model = torch.compile(raw) if a.compile else raw

decay = [p for p in raw.parameters() if p.dim() >= 2]
nodecay = [p for p in raw.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                        lr=a.lr, betas=(0.9, 0.95), fused=True)
start = 0

if a.resume and os.path.exists(f"{a.out}/last.pt"):
    ck = torch.load(f"{a.out}/last.pt", map_location=dev)
    raw.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck["it"] + 1

def lr_at(it):
    if it < a.warmup: return a.lr * (it + 1) / a.warmup
    pr = (it - a.warmup) / max(1, a.iters - a.warmup)
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * pr)))

length = a.block + (1 if a.mode == "ar" else 0)
t0 = time.time()
for it in range(start, a.iters):
    for g in opt.param_groups: g["lr"] = lr_at(it)
    tot = 0.0
    for _ in range(a.accum):
        batch = get_batch(train, a.bs, length, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = compute_loss(model, batch, a.mode) / a.accum
        loss.backward(); tot += loss.item()
    torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    if it % 50 == 0:
        tps = a.bs * a.accum * a.block * 50 / (time.time() - t0) if it > start else 0
        print(f"it {it} loss {tot:.4f} lr {lr_at(it):.2e} tok/s {tps:,.0f}"); t0 = time.time()
    if (it + 1) % a.eval_every == 0 or it + 1 == a.iters:
        v = evaluate(model, val, a.mode, a.bs, a.block, iters=50, device=dev)
        print(f"== it {it+1} val {v:.4f} nats/tok  ppl<= {math.exp(v):.2f}")
        ck = {"model": raw.state_dict(), "cfg": asdict(cfg), "opt": opt.state_dict(), "it": it}
        torch.save(ck, f"{a.out}/last.pt")
