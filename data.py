import argparse, itertools, os, numpy as np, tiktoken
from datasets import load_dataset
from tqdm import tqdm

def encode_split(split, path, field, max_docs):
    enc = tiktoken.get_encoding("gpt2"); eot = enc.eot_token
    if max_docs: split = split.select(range(min(max_docs, len(split))))
