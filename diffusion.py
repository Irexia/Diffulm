import numpy as np, torch, torch.nn.functional as F
from model import MASK_ID

def get_batch(data, bs, length, device):
    ix = torch.randint(len(data) - length - 1, (bs,))
    x = torch.stack([torch.from_numpy(data[i:i + length].astype(np.int64)) for i in ix])
    return x.to(device, non_blocking=True)