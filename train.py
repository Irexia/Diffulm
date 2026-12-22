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