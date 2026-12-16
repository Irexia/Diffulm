import argparse, itertools, os, numpy as np, tiktoken
from datasets import load_dataset
from tqdm import tqdm

def encode_split(split, path, field, max_docs):
    enc = tiktoken.get_encoding("gpt2"); eot = enc.eot_token
    if max_docs: split = split.select(range(min(max_docs, len(split))))
    with open(path, "wb") as f:
        for i in tqdm(range(0, len(split), 1000), desc=path):
            texts = split[i:i + 1000][field]
            toks = enc.encode_ordinary_batch(texts, num_threads=8)
            arr = np.fromiter(itertools.chain.from_iterable(t + [eot] for t in toks), dtype=np.uint16)
            f.write(arr.tobytes())
