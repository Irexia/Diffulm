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

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="roneneldan/TinyStories")
    p.add_argument("--field", default="text")
    p.add_argument("--max_docs", type=int, default=0)
    p.add_argument("--out", default="data")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ds = load_dataset(a.dataset)
    if "validation" not in ds:
        s = ds["train"].train_test_split(test_size=0.005, seed=1)
        ds = {"train": s["train"], "validation": s["test"]}
    encode_split(ds["train"], f"{a.out}/train.bin", a.field, a.max_docs)
    encode_split(ds["validation"], f"{a.out}/val.bin", a.field, min(a.max_docs, 20000) if a.max_docs else 0)
    