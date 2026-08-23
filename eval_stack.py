#!/usr/bin/env python
"""Evaluate a StackedLoop checkpoint: val CE / ppl / bpb as a function of the
number of loop applications k, on the FULL val split.

k = 0 is included and matters: it bypasses the looped block entirely. Three
outcomes have to be told apart, and only the k=0 row does it —

  CE(0) >> CE(1) ~ CE(K)   the loop does real work, and one application
                           already extracts all of it (redundant loops:
                           they can be dropped, which is the hypothesis)
  CE(0) ~  CE(1) ~ CE(K)   the loop block learned to be (near) the identity;
                           "redundant" because it never did anything
  CE(0) >> CE(1) >> CE(K)  depth keeps paying; the loops are NOT redundant
"""

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from eval import unigram_baseline
from simloop.data import TokenBins
from simloop.losses import diagnostics
from simloop.stack import StackConfig, StackedLoop


@torch.no_grad()
def sweep(model, bins, k_max, batch_size, seq_len, device, diag_batches=2):
    nll = np.zeros(k_max + 1, dtype=np.float64)
    ntok = 0
    diags = [dict() for _ in range(k_max + 1)]
    n_diag = 0
    for bi, (x, y) in enumerate(bins.sequential_batches(batch_size, seq_len)):
        x, y = x.to(device), y.to(device)
        h = model.enter(x)
        prev = h
        for k in range(k_max + 1):
            if k > 0:
                h = model.loop_once(h)
            lg = model.logits_at(h)
            nll[k] += F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(),
                                      y.reshape(-1), reduction="sum").item()
            if bi < diag_batches and k > 0:
                for key, v in diagnostics(prev, h).items():
                    diags[k][key] = diags[k].get(key, 0.0) + v
                prev = h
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
    ap.add_argument("--k-max", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    assert ck.get("arch") == "stack", f"{args.ckpt} is not a stack checkpoint"
    mcfg = StackConfig(**ck["model_cfg"])
    model = StackedLoop(mcfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    K_train = ck.get("K", ck.get("train_cfg", {}).get("K"))
    print(f"loaded {args.ckpt} (step {ck.get('step')}, "
          f"{ck.get('tokens_seen', 0):,} tokens, trained at K={K_train}) | "
          f"params {model.num_params():,}")
    print(f"  {model.describe(K_train or 1)}")

    bins = TokenBins.from_dir(args.data_dir, "val")
    meta_path = os.path.join(args.data_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    bpt = (meta["val_bytes"] / meta["val_tokens"]) if meta.get("val_tokens") else None
    seq_len = mcfg.max_seq_len

    nll, ntok, diags = sweep(model, bins, args.k_max, args.batch_size, seq_len, device)
    uni_ce = unigram_baseline(args.data_dir, bins, mcfg.vocab_size,
                              args.batch_size, seq_len)

    fmt = lambda ce: (f"ce={ce:.4f}  ppl={math.exp(min(ce, 20.0)):>9.2f}"
                      + (f"  bpb={(ce / math.log(2)) / bpt:.4f}" if bpt else ""))
    print(f"\nval tokens covered: {ntok:,}"
          + (f" | bytes/token {bpt:.3f}" if bpt else " | no meta.json: no bpb"))
    print(f"reference  uniform (ln V) : {fmt(math.log(mcfg.vocab_size))}")
    if uni_ce is not None:
        print(f"reference  unigram (train): {fmt(uni_ce)}   <- the line to beat")

    rows = []
    print(f"\n{'k':>3} {'ce':>8} {'ppl':>10} {'bpb':>7} {'d_ce':>8} "
          f"{'rel_step':>9} {'step_cos':>9} {'norm':>8} {'PFLOP/tok':>11}")
    for k in range(args.k_max + 1):
        ce = nll[k] / ntok
        d = diags[k]
        dce = (nll[k - 1] / ntok - ce) if k > 0 else float("nan")
        rows.append({"k": k, "ce": ce, "ppl": math.exp(min(ce, 20.0)),
                     "bpb": (ce / math.log(2)) / bpt if bpt else None,
                     "delta_ce": None if k == 0 else dce,
                     "flops_per_token": model.flops_per_token(k, seq_len,
                                                              backward=False),
                     **d})
        print(f"{k:>3} {ce:>8.4f} {math.exp(min(ce, 20.0)):>10.2f} "
              f"{((ce / math.log(2)) / bpt) if bpt else float('nan'):>7.4f} "
              f"{dce:>8.4f} {d.get('rel_step', float('nan')):>9.4f} "
              f"{d.get('step_cos', float('nan')):>9.4f} "
              f"{d.get('state_norm', float('nan')):>8.2f} "
              f"{model.flops_per_token(k, seq_len, backward=False) / 1e9:>11.4f}")

    ce = nll / ntok
    best_k = int(np.argmin(ce))
    gain_loop = float(ce[0] - ce[1])          # what the FIRST application buys
    gain_extra = float(ce[1] - ce[best_k])    # what every further one buys
    print(f"\nbest k = {best_k} (ce {ce[best_k]:.4f})")
    print(f"  first loop application buys : {gain_loop:+.4f} nats  (k=0 -> k=1)")
    print(f"  all further applications buy: {gain_extra:+.4f} nats  (k=1 -> k={best_k})")
    mean_rel = float(np.mean([diags[k].get("rel_step", 0.0)
                              for k in range(1, args.k_max + 1)]))
    if (K_train or 1) <= 1:
        verdict = ("TRAINED UNLOOPED (K=1): the k>1 rows show how a model "
                   "trained at one application behaves when looped anyway, "
                   "not whether looping pays.")
    elif gain_loop < 0.02 and mean_rel < 0.02:
        verdict = ("LOOP IS A NO-OP: the block barely moves the state and "
                   "bypassing it costs nothing. Redundant, but never useful.")
    elif gain_extra < 0.02:
        verdict = ("LOOPS ARE REDUNDANT: the first application does the work, "
                   "further ones buy nothing -> they can be dropped.")
    else:
        verdict = (f"LOOPS STILL PAY: depth keeps buying CE up to k={best_k}.")
    print(f"  mean rel_step over k=1..{args.k_max}: {mean_rel:.4f}")
    print(f"  VERDICT: {verdict}")

    out = args.out or os.path.join(os.path.dirname(args.ckpt) or ".",
                                   "eval_results.json")
    with open(out, "w") as f:
        json.dump({"ckpt": args.ckpt, "arch": "stack", "K_train": K_train,
                   "k_max": args.k_max, "val_tokens": ntok,
                   "params": model.num_params(),
                   "uniform_ce": math.log(mcfg.vocab_size), "unigram_ce": uni_ce,
                   "best_k": best_k, "gain_first_loop": gain_loop,
                   "gain_extra_loops": gain_extra, "mean_rel_step": mean_rel,
                   "verdict": verdict, "rows": rows}, f, indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
