"""Iterative parallel decoding for the masked-diffusion LM.
 - remask='confidence': at each step commit the k most confident masked positions (low-confidence remasking)
 - remask='random'    : commit random positions (ablation baseline)
 - block_len < gen_len: semi-autoregressive block decoding (LLaDA-style)
"""
import argparse, math, torch, tiktoken
from model import load_model, MASK_ID, GPT2_VOCAB

@torch.no_grad()
def generate(model, prompt, gen_len, steps, block_len=None, temperature=0.0, remask="confidence", trace=False):
    dev, (B, P) = prompt.device, prompt.shape
    assert P + gen_len <= model.c.block_size
    x = torch.cat([prompt, torch.full((B, gen_len), MASK_ID, device=dev, dtype=prompt.dtype)], 1)
    block_len = block_len or gen_len
    assert gen_len % block_len == 0
    nb = gen_len // block_len; spb = max(1, steps // nb)
    frames = [x.clone()] if trace else []
    for b in range(nb):
        s, e = P + b * block_len, P + (b + 1) * block_len
        for i in range(spb):
            masked = x == MASK_ID
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
            logits[..., GPT2_VOCAB:] = float("-inf")
            if temperature > 0:
                g = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-10)).clamp_min(1e-10))
                pred = (logits / temperature + g).argmax(-1)
            else:
                pred = logits.argmax(-1)
            if remask == "confidence":
                conf = torch.softmax(logits, -1).gather(-1, pred[..., None]).squeeze(-1)
            else:
                conf = torch.rand(pred.shape, device=dev)
            conf = torch.where(masked, conf, torch.full_like(conf, float("-inf")))
            conf[:, e:] = float("-inf")                       # only current block
            n_rem = int(masked[0, s:e].sum())
            if n_rem == 0: break
            k = math.ceil(n_rem / (spb - i))
            idx = conf.topk(k, dim=-1).indices
            x = x.scatter(1, idx, pred.gather(1, idx))
            if trace: frames.append(x.clone())
    return x[:, P:], frames
@torch.no_grad()
def ar_generate(model, prompt, gen_len, temperature=1.0):
    """Naive AR sampling (no KV cache) used only as a quality reference for the benchmark."""
    x = prompt
    for _ in range(gen_len):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)[:, -1].float()
        logits[:, GPT2_VOCAB:] = float("-inf")
        nxt = torch.multinomial(torch.softmax(logits / max(temperature, 1e-4), -1), 1)
        x = torch.cat([x, nxt], 1)
    return x[:, prompt.shape[1]:]
