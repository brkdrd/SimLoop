#!/usr/bin/env python
"""Evaluate a SimLoop checkpoint: val CE / perplexity / bits-per-byte as a
function of loop count k (the headline curve), plus per-k diagnostics.

bpb uses the val byte count recorded by prepare_data.py; since the sequential
tiling drops the first token per shard and a <seq_len tail, bpb is scaled by
(covered_tokens / val_tokens) — a <0.2% correction, noted in the output.
"""

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from simloop.data import TokenBins
from simloop.losses import diagnostics
from simloop.model import SimLoop, SimLoopConfig


def unigram_baseline(data_dir, val_bins, vocab_size, batch_size, seq_len):
    """CE (nats/token) of a context-free unigram model: frequencies fit on
    TRAIN (Laplace-smoothed), evaluated on the same val targets the model
    sees. This is the trivial baseline any real LM must beat — uniform
    (ln V) is far too weak a reference."""
    try:
        train = TokenBins.from_dir(data_dir, "train")
    except FileNotFoundError:
        return None
    counts = np.zeros(vocab_size, dtype=np.int64)
    for arr in train.arrs:
        for s in range(0, len(arr), 10_000_000):
            counts += np.bincount(np.asarray(arr[s:s + 10_000_000], dtype=np.int64),
                                  minlength=vocab_size)
    logp = np.log((counts + 1.0) / (counts.sum() + vocab_size))
    nll, n = 0.0, 0
    for _, y in val_bins.sequential_batches(batch_size, seq_len):
        yn = y.numpy()
        nll -= logp[yn].sum()
        n += yn.size
    return nll / max(n, 1)


@torch.no_grad()
def cycle_spectrum(model, bins, k_max, batch_size, seq_len, device,
                   max_lag=6, n_batches=2):
    """Mean cos(z_k, z_{k+lag}) over k, for lag = 1..max_lag.

    A loop that makes monotone progress decays smoothly with lag. A period-p
    limit cycle (z_{k+p} ~ z_k) shows a clear PEAK at lag = p: the state is
    far from its immediate neighbours but returns to itself every p steps,
    which satisfies any consecutive-dissimilarity objective while going
    nowhere."""
    sums = torch.zeros(max_lag, dtype=torch.float64)
    counts = torch.zeros(max_lag, dtype=torch.float64)
    for bi, (x, _) in enumerate(bins.sequential_batches(batch_size, seq_len)):
        if bi >= n_batches:
            break
        z = model.embed(x.to(device))
        states = [model.post(z)]
        for _ in range(k_max):
            z = model.step(z)
            states.append(model.post(z))
        for lag in range(1, max_lag + 1):
            for k in range(1, len(states) - lag):
                sums[lag - 1] += F.cosine_similarity(
                    states[k].float(), states[k + lag].float(), dim=-1).mean().item()
                counts[lag - 1] += 1
    return (sums / counts.clamp_min(1)).tolist()


@torch.no_grad()
def sweep(model, bins, k_max, batch_size, seq_len, device, diag_batches=2):
    """One streaming pass: at each loop step compute logits and accumulate
    per-k NLL. States at k are identical whether we stop at k or continue
    (eval mode is deterministic), so one pass covers every k."""
    nll = torch.zeros(k_max, dtype=torch.float64)
    ntok = 0
    diags = [dict() for _ in range(k_max)]
    n_diag = 0
    for bi, (x, y) in enumerate(bins.sequential_batches(batch_size, seq_len)):
        x, y = x.to(device), y.to(device)
        z = model.embed(x)
        prev_post = model.post(z)
        for k in range(k_max):
            z = model.step(z)
            logits = model.logits(z)
            nll[k] += F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                      y.reshape(-1), reduction="sum").item()
            if bi < diag_batches:
                post = model.post(z)
                d = diagnostics(prev_post, post)
                for key, v in d.items():
                    diags[k][key] = diags[k].get(key, 0.0) + v
                prev_post = post
        if bi < diag_batches:
            n_diag += 1
        ntok += y.numel()
    for dk in diags:
        for key in dk:
            dk[key] /= max(n_diag, 1)
    return nll, ntok, diags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--k-max", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default=None, help="json output path")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    mcfg = SimLoopConfig(**ck["model_cfg"])
    model = SimLoop(mcfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"loaded {args.ckpt} (step {ck.get('step')}, "
          f"{ck.get('tokens_seen', 0):,} tokens) | params {model.num_params():,}")

    bins = TokenBins.from_dir(args.data_dir, "val")
    meta_path = os.path.join(args.data_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    seq_len = mcfg.max_seq_len

    nll, ntok, diags = sweep(model, bins, args.k_max, args.batch_size,
                             seq_len, device)

    # reference lines
    uni_ce = unigram_baseline(args.data_dir, bins, mcfg.vocab_size,
                              args.batch_size, seq_len)
    unif_ce = math.log(mcfg.vocab_size)

    rows = []
    bytes_per_tok = (meta["val_bytes"] / meta["val_tokens"]) if meta else None
    print(f"\nval tokens covered: {ntok:,}"
          + (f" | val bytes/token: {bytes_per_tok:.3f}" if meta else " | no meta.json: bpb unavailable"))
    fmt = lambda ce: (f"ce={ce:.4f}  ppl={math.exp(min(ce, 20.0)):>9.2f}"
                      + (f"  bpb={(ce / math.log(2)) / bytes_per_tok:.4f}"
                         if bytes_per_tok else ""))
    print(f"reference  uniform (ln V) : {fmt(unif_ce)}")
    if uni_ce is not None:
        print(f"reference  unigram (train): {fmt(uni_ce)}   <- the line to beat")
    hdr = f"{'k':>3} {'ce':>8} {'ppl':>10} {'bpb':>7} {'step_cos':>9} {'rel_step':>9} {'std_ratio':>10} {'erank':>7}"
    print(hdr)
    for k in range(args.k_max):
        ce = nll[k].item() / ntok
        ppl = math.exp(min(ce, 20.0))
        bpb = (ce / math.log(2)) / bytes_per_tok if bytes_per_tok else float("nan")
        d = diags[k]
        rows.append({"k": k + 1, "ce": ce, "ppl": ppl, "bpb": bpb, **d})
        print(f"{k + 1:>3} {ce:>8.4f} {ppl:>10.2f} {bpb:>7.4f} "
              f"{d.get('step_cos', float('nan')):>9.4f} {d.get('rel_step', float('nan')):>9.4f} "
              f"{d.get('std_ratio', float('nan')):>10.4f} {d.get('erank', float('nan')):>7.1f}")

    lags = cycle_spectrum(model, bins, args.k_max, args.batch_size, seq_len, device)
    best_lag = max(range(len(lags)), key=lambda i: lags[i]) + 1
    print("\ncycle spectrum  mean cos(z_k, z_k+lag):")
    print("  " + "  ".join(f"lag{i + 1}:{v:.4f}" for i, v in enumerate(lags)))
    if best_lag > 1 and lags[best_lag - 1] > lags[0] + 0.02:
        print(f"  !! PERIOD-{best_lag} LIMIT CYCLE: the state returns to itself "
              f"every {best_lag} steps while differing from its neighbours.")
        print("  !! Consecutive-dissimilarity objectives (progress hinge, "
              "loop_ce) are fully satisfied by this and it computes nothing.")
    else:
        print("  monotone decay with lag: no limit cycle detected")

    out = args.out or os.path.join(os.path.dirname(args.ckpt) or ".", "eval_results.json")
    with open(out, "w") as f:
        json.dump({"ckpt": args.ckpt, "k_max": args.k_max, "val_tokens": ntok,
                   "uniform_ce": unif_ce, "unigram_ce": uni_ce,
                   "cycle_spectrum": lags, "cycle_peak_lag": best_lag,
                   "rows": rows}, f, indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
