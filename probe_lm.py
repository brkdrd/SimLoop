#!/usr/bin/env python
"""Linear probe: is there linguistically useful information in the loop states?

Freezes the model and trains ONE linear readout (d -> vocab) per probe depth
on frozen post-RMSNorm states, then reports val CE/ppl/bpb per depth. This
separates two things every phase-1 eval has conflated:

  "are the representations informative?"   <- what this measures
  "is the tied LM head trained?"           <- why val_ce sits above ln(V)

The readout has a bias, so a probe with zero weight reproduces the unigram
distribution exactly. **Unigram is therefore the probe's floor, and any
CE below it is context information the loop state actually carries.**

A randomly-initialised model of the same shape is probed as a control
(--no-control to skip). Beating the control is the claim that TRAINING
produced the information, not that a wide linear map on any 384-d features
can fit token statistics.

The probe heads are diagnostic: they are discarded, never saved into a
checkpoint, and do not count toward the model's parameter budget.
"""

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval import unigram_baseline
from simloop.data import TokenBins
from simloop.model import SimLoop, SimLoopConfig


def train_heads(model, mcfg, train_bins, depths, tokens, batch_size, seq_len,
                lr, device, label, seed=0):
    """Train one frozen-feature linear readout per depth, jointly (one
    backbone pass serves every head)."""
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()                                   # dropout off: features must be deterministic
    heads = nn.ModuleList([nn.Linear(mcfg.d_model, mcfg.vocab_size)
                           for _ in depths]).to(device)
    opt = torch.optim.AdamW(heads.parameters(), lr=lr, weight_decay=0.0,
                            betas=(0.9, 0.95))
    steps = max(1, tokens // (batch_size * seq_len))
    warm = max(1, steps // 20)
    rng = np.random.default_rng(seed)
    kmax = max(depths)
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda" else torch.autocast("cpu", enabled=False))

    for step in range(steps):
        cur = (lr * (step + 1) / warm if step < warm else
               lr * (0.1 + 0.45 * (1 + math.cos(math.pi * (step - warm)
                                                / max(1, steps - warm)))))
        for g in opt.param_groups:
            g["lr"] = cur
        x, y = train_bins.sample(rng, batch_size, seq_len)
        x, y = x.to(device), y.to(device)
        with torch.no_grad(), autocast:
            _, states = model.forward_loops(model.embed(x), kmax, collect=True)
            feats = [model.post(states[k]).float().detach() for k in depths]
        loss = torch.zeros((), device=device)
        for head, f in zip(heads, feats):
            lg = head(f)
            loss = loss + F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                          y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            print(f"  [{label}] step {step + 1}/{steps} "
                  f"mean_ce={loss.item() / len(depths):.4f} lr={cur:.2e}",
                  flush=True)
    return heads


@torch.no_grad()
def eval_heads(model, heads, depths, val_bins, batch_size, seq_len, device):
    model.eval()
    kmax = max(depths)
    nll = torch.zeros(len(depths), dtype=torch.float64)
    ntok = 0
    for x, y in val_bins.sequential_batches(batch_size, seq_len):
        x, y = x.to(device), y.to(device)
        _, states = model.forward_loops(model.embed(x), kmax, collect=True)
        for i, k in enumerate(depths):
            lg = heads[i](model.post(states[k]).float())
            nll[i] += F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                      y.reshape(-1), reduction="sum").item()
        ntok += y.numel()
    return (nll / max(ntok, 1)).tolist(), ntok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--depths", default="1,2,4,8,16")
    ap.add_argument("--tokens", type=int, default=10_000_000,
                    help="probe training tokens (diagnostic, heads discarded)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    mcfg = SimLoopConfig(**ck["model_cfg"])
    depths = [int(d) for d in args.depths.split(",")]
    seq_len = mcfg.max_seq_len

    train_bins = TokenBins.from_dir(args.data_dir, "train")
    val_bins = TokenBins.from_dir(args.data_dir, "val")
    meta_path = os.path.join(args.data_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    bpt = (meta["val_bytes"] / meta["val_tokens"]) if meta else None

    uni = unigram_baseline(args.data_dir, val_bins, mcfg.vocab_size,
                           args.batch_size, seq_len)
    print(f"loaded {args.ckpt} (step {ck.get('step')}, "
          f"{ck.get('tokens_seen', 0):,} tokens)")
    print(f"probing depths {depths} with {args.tokens:,} tokens per head\n")

    runs = {}
    model = SimLoop(mcfg).to(device)
    model.load_state_dict(ck["model"])
    heads = train_heads(model, mcfg, train_bins, depths, args.tokens,
                        args.batch_size, seq_len, args.lr, device, "trained")
    runs["trained"], ntok = eval_heads(model, heads, depths, val_bins,
                                       args.batch_size, seq_len, device)
    if not args.no_control:
        torch.manual_seed(1234)
        ctrl = SimLoop(mcfg).to(device)          # same shape, never trained
        cheads = train_heads(ctrl, mcfg, train_bins, depths, args.tokens,
                             args.batch_size, seq_len, args.lr, device, "control")
        runs["control"], _ = eval_heads(ctrl, cheads, depths, val_bins,
                                        args.batch_size, seq_len, device)

    fmt = lambda ce: (f"{ce:>8.4f} {math.exp(min(ce, 20.0)):>10.2f} "
                      + (f"{(ce / math.log(2)) / bpt:>7.4f}" if bpt else "      -"))
    print(f"\nval tokens: {ntok:,}")
    print(f"{'':>5} {'ce':>8} {'ppl':>10} {'bpb':>7}")
    print(f"{'unif':>5} {fmt(math.log(mcfg.vocab_size))}")
    print(f"{'unig':>5} {fmt(uni)}   <- probe floor (bias alone reaches this)")
    print(f"\n{'k':>5} {'ce':>8} {'ppl':>10} {'bpb':>7} {'vs unigram':>11}"
          + ("" if args.no_control else f" {'control':>9} {'vs ctrl':>9}"))
    rows = []
    for i, k in enumerate(depths):
        ce = runs["trained"][i]
        row = {"k": k, "ce": ce, "ppl": math.exp(min(ce, 20.0)),
               "bpb": (ce / math.log(2)) / bpt if bpt else None,
               "vs_unigram": uni - ce}
        line = f"{k:>5} {fmt(ce)} {uni - ce:>+11.4f}"
        if not args.no_control:
            cc = runs["control"][i]
            row["control_ce"] = cc
            row["vs_control"] = cc - ce
            line += f" {cc:>9.4f} {cc - ce:>+9.4f}"
        rows.append(row)
        print(line)
    print("\nvs unigram > 0 means the state carries context beyond token "
          "frequency.\nvs ctrl > 0 means TRAINING produced it, not the "
          "probe's own capacity.")

    out = args.out or os.path.join(os.path.dirname(args.ckpt) or ".",
                                   "probe_lm_results.json")
    json.dump({"ckpt": args.ckpt, "depths": depths, "probe_tokens": args.tokens,
               "uniform_ce": math.log(mcfg.vocab_size), "unigram_ce": uni,
               "rows": rows}, open(out, "w"), indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
