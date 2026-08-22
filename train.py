#!/usr/bin/env python
"""Phase-1 SimLoop training: siamese loop-consistency on a looped Qwen3-style
block. See CLAUDE.md section 6.

Per optimizer step:
  * sample ONE pair depth n with P(n) proportional to (n+1)**pair_power,
    n in [n_min, K-1]; the matched depth is n+1 (fix: one pair per batch,
    weighted toward later depths);
  * run TWO forward passes of the same batch with independent dropout masks
    (the augmentation), each for n+1 loops;
  * symmetric SimSiam loss between post-RMSNorm states at depth n+1, per
    token, stop-grad on the target side (fix: matched depth, symmetrized).

Off by default (phase-1 = consistency only): ce_weight (anytime CE at the
sampled depth), var/cov (VICReg fallback vs batch collapse), progress
(anti-fixed-point hinge, per-loop weight alpha**n).

Token accounting: unique data tokens consumed = batch*seq per optimizer step
(both branches see the SAME tokens; the second pass costs FLOPs, not budget).
Training stops at max_tokens (task cap: 100M).
"""

import argparse
import contextlib
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from simloop.data import TokenBins
from simloop.losses import (consistency_loss, covariance_loss, diagnostics,
                            loop_ce, progress_loss, token_cos, variance_loss)
from simloop.model import SimLoop, SimLoopConfig


@dataclass
class TrainConfig:
    K: int = 16                 # max loop depth reached during training
    n_min: int = 1              # min pair index n (matched depth = n+1)
    pair_power: float = 1.0     # P(n) ~ (n+1)**pair_power
    batch_size: int = 32
    grad_accum: int = 1
    seq_len: int = 512
    max_tokens: int = 100_000_000
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 300
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    consist_weight: float = 1.0
    ce_weight: float = 0.0
    var_weight: float = 0.0
    cov_weight: float = 0.0
    progress_weight: float = 0.0
    progress_margin: float = 0.5
    progress_alpha: float = 1.0  # per-loop decay of progress weight
    loop_ce_weight: float = 0.0  # MAXIMIZE cross-entropy between z_n, z_n+1
    loop_ce_tau: float = 1.0     # softmax temperature over the feature dim
    loop_ce_alpha: float = 1.0   # per-loop decay: weight *= alpha**n
    loop_ce_mode: str = "ce"     # "ce" = H(p_n)+KL; "kl" = divergence only
    loop_ce_cap: float = 0.0     # >0: saturate the maximized term at this value
    # Depth schedule: trades repulsion (loop_ce) for consistency as depth
    # grows. "power" gives w_rep(n) = n**-p, w_cons(n) = 1 - n**-p.
    depth_schedule: str = "none"   # "none" | "power" | "hill"
    depth_schedule_power: float = 1.0
    depth_schedule_n0: float = 6.0  # "hill": step where rep/cons cross at 0.5
    all_steps: bool = False         # loss at EVERY step, one averaged backward
    grad_checkpoint: bool = True
    log_every: int = 20
    eval_every: int = 500
    val_batches: int = 16
    ckpt_every: int = 1000
    best_metric: str = "val_consistency"  # lower is better
    seed: int = 1337


def load_config(path):
    with open(path) as f:
        d = json.load(f)
    return SimLoopConfig(**d["model"]), TrainConfig(**d["train"])


def sample_pair_depth(rng, t: TrainConfig):
    ns = np.arange(t.n_min, t.K)
    w = (ns + 1.0) ** t.pair_power
    return int(rng.choice(ns, p=w / w.sum()))


def depth_weights(n, t):
    """(w_repulsion, w_consistency) at pair depth n.

    Power law is the only form that is genuinely scale-free: the relative
    decay w(2n)/w(n) = 2**-p is independent of n, so the schedule has no
    characteristic depth and remains meaningful for arbitrarily many loops.
    An exponential a**n dies at a fixed scale ~1/ln(1/a) and would zero the
    repulsion past a handful of loops regardless of how many are run.
    """
    if t.depth_schedule == "none":
        return 1.0, 1.0
    if t.depth_schedule == "power":
        w_rep = float(n) ** (-t.depth_schedule_power)
        return w_rep, 1.0 - w_rep
    if t.depth_schedule == "hill":
        # w_rep(n) = 1 / (1 + (n/n0)**p): crossover (w_rep = 0.5) sits
        # exactly at n0, decoupled from p which sets how fast it falls
        # after. Asymptotically w_rep ~ (n0/n)**p, so the tail is still a
        # power law and the schedule stays scale-free for large n.
        w_rep = 1.0 / (1.0 + (float(n) / t.depth_schedule_n0)
                       ** t.depth_schedule_power)
        return w_rep, 1.0 - w_rep
    raise ValueError(f"unknown depth_schedule: {t.depth_schedule}")


def _consist(model, pa, pb):
    """Symmetric consistency; routes through the MLP predictor when present
    (SimSiam form: D(h(p1), sg(z2))/2 + D(h(p2), sg(z1))/2)."""
    if model.predictor is not None:
        return (-0.5 * token_cos(model.predictor(pa), pb.detach())
                - 0.5 * token_cos(model.predictor(pb), pa.detach()))
    return consistency_loss(pa, pb)


def loss_step_all(model, x, y, t: TrainConfig, need_diag=False):
    """Loss evaluated at EVERY loop step, averaged into one backward pass.

    Both dropout branches are run once for K steps; the pair (n, n+1) then
    contributes for every n in [n_min, K-1]. Averaging the per-step losses
    and calling backward once is exactly the mean of the per-step gradients
    (gradients are linear in the loss), at a fraction of the cost of K
    separate backward passes.
    """
    za, sa = model.forward_loops(model.embed_aug(x), t.K,
                                 grad_checkpoint=t.grad_checkpoint, collect=True)
    pa = [model.post(s) for s in sa]                      # index 0..K
    pb = None
    if t.consist_weight > 0:
        _, sb = model.forward_loops(model.embed_aug(x), t.K,
                                    grad_checkpoint=t.grad_checkpoint,
                                    collect=True)
        pb = [model.post(s) for s in sb]

    ns = list(range(t.n_min, t.K))
    acc, total = {}, torch.zeros((), device=x.device, dtype=torch.float32)
    prof = {"n": ns, "consist_cos": [], "loop_ce_kl": [], "w_rep": []}

    def add(key, value, weight):
        acc[key] = acc.get(key, 0.0) + value.detach()
        return weight * value

    for n in ns:
        w_rep, w_cons = depth_weights(n, t)
        step_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        if t.consist_weight > 0 and t.consist_weight * w_cons > 1e-8:
            c = _consist(model, pa[n + 1], pb[n + 1])
            step_loss = step_loss + add("consist", c, t.consist_weight * w_cons)
            prof["consist_cos"].append(round(-c.item(), 5))
        else:
            prof["consist_cos"].append(None)
        if t.loop_ce_weight > 0:
            val, h, kl = loop_ce(pa[n], pa[n + 1], t.loop_ce_tau,
                                 t.loop_ce_mode, t.loop_ce_cap)
            acc["loop_ce"] = acc.get("loop_ce", 0.0) + val.detach()
            acc["loop_ce_h"] = acc.get("loop_ce_h", 0.0) + h
            acc["loop_ce_kl"] = acc.get("loop_ce_kl", 0.0) + kl
            step_loss = step_loss - (t.loop_ce_weight * w_rep
                                     * (t.loop_ce_alpha ** n)) * val
            prof["loop_ce_kl"].append(float(f"{kl.item():.3e}"))
        else:
            prof["loop_ce_kl"].append(None)
        if t.var_weight > 0:
            step_loss = step_loss + add("var", variance_loss(pa[n + 1]),
                                        t.var_weight)
        if t.cov_weight > 0:
            step_loss = step_loss + add("cov", covariance_loss(pa[n + 1]),
                                        t.cov_weight)
        if t.progress_weight > 0:
            step_loss = step_loss + add(
                "progress", progress_loss(pa[n], pa[n + 1], t.progress_margin),
                t.progress_weight * (t.progress_alpha ** n))
        if t.ce_weight > 0:
            logits = model.logits(sa[n + 1])
            step_loss = step_loss + add(
                "ce", F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                      y.reshape(-1)), t.ce_weight)
        prof["w_rep"].append(round(w_rep, 4))
        total = total + step_loss

    total = total / len(ns)
    parts = {k: v / len(ns) for k, v in acc.items()}
    diag = None
    if need_diag:
        diag = diagnostics(pa[-2].detach(), pa[-1].detach())
        with torch.no_grad():
            prof["std_ratio"] = [round(diagnostics(pa[n].detach(),
                                                   pa[n + 1].detach())["std_ratio"], 5)
                                 for n in ns]
        diag["profile"] = prof
    return total, parts, diag


def loss_step(model, x, y, t: TrainConfig, n, need_diag=False):
    """One siamese forward at pair depth n. Returns (loss, parts, diag)."""
    collect = need_diag or t.progress_weight > 0 or t.loop_ce_weight > 0
    za, sa = model.forward_loops(model.embed_aug(x), n + 1,
                                 grad_checkpoint=t.grad_checkpoint,
                                 collect=collect)
    pa = model.post(za)
    parts = {}
    loss = torch.zeros((), device=x.device, dtype=torch.float32)
    w_rep, w_cons = depth_weights(n, t)
    eff_consist = t.consist_weight * w_cons
    if eff_consist > 1e-8:
        # second dropout branch only exists to serve the consistency term
        zb, _ = model.forward_loops(model.embed_aug(x), n + 1,
                                    grad_checkpoint=t.grad_checkpoint)
        parts["consist"] = _consist(model, pa, model.post(zb))
        loss = loss + eff_consist * parts["consist"]
    if t.ce_weight > 0:
        logits = model.logits(za)
        parts["ce"] = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                      y.reshape(-1))
        loss = loss + t.ce_weight * parts["ce"]
    if t.var_weight > 0:
        parts["var"] = variance_loss(pa)
        loss = loss + t.var_weight * parts["var"]
    if t.cov_weight > 0:
        parts["cov"] = covariance_loss(pa)
        loss = loss + t.cov_weight * parts["cov"]
    if t.progress_weight > 0:
        parts["progress"] = progress_loss(model.post(sa[-2]), pa, t.progress_margin)
        loss = loss + t.progress_weight * (t.progress_alpha ** n) * parts["progress"]
    if t.loop_ce_weight > 0:
        val, h, kl = loop_ce(model.post(sa[-2]), pa, t.loop_ce_tau,
                             t.loop_ce_mode, t.loop_ce_cap)
        parts["loop_ce"], parts["loop_ce_h"], parts["loop_ce_kl"] = val, h, kl
        # subtracted: this term is MAXIMIZED
        loss = loss - (t.loop_ce_weight * w_rep * (t.loop_ce_alpha ** n)) * val
    diag = None
    if need_diag:
        diag = diagnostics(model.post(sa[-2]).detach(), pa.detach())
    return loss, parts, diag


@torch.no_grad()
def validate(model, val_bins, mcfg, t: TrainConfig, device, seed=12345):
    """val_consistency: dropout ON (it IS the augmentation) with forked, fixed
    RNG so the metric is comparable across evals. val_ce/ppl: dropout OFF,
    deterministic, at depth K."""
    was_training = model.training
    devices = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
    model.train()
    cons, var_l, cov_l, lce = [], [], [], []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed_all(seed)
        for x, _ in val_bins.sequential_batches(t.batch_size, t.seq_len, t.val_batches):
            x = x.to(device)
            za, sa = model.forward_loops(model.embed_aug(x), t.K,
                                         collect=t.loop_ce_weight > 0)
            zb, _ = model.forward_loops(model.embed_aug(x), t.K)
            pa = model.post(za)
            cons.append(_consist(model, pa, model.post(zb)).item())
            var_l.append(variance_loss(pa).item())
            cov_l.append(covariance_loss(pa).item())
            if t.loop_ce_weight > 0:
                lce.append(loop_ce(model.post(sa[-2]), pa, t.loop_ce_tau,
                                   t.loop_ce_mode, t.loop_ce_cap)[0].item())
    model.eval()
    nll, ntok = 0.0, 0
    for x, y in val_bins.sequential_batches(t.batch_size, t.seq_len, t.val_batches):
        x, y = x.to(device), y.to(device)
        z, _ = model.forward_loops(model.embed(x), t.K)
        logits = model.logits(z)
        nll += F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                               y.reshape(-1), reduction="sum").item()
        ntok += y.numel()
    model.train(was_training)
    ce = nll / max(ntok, 1)
    v_cons, v_var, v_cov = map(lambda a: float(np.mean(a)), (cons, var_l, cov_l))
    # weighted SSL objective on val; reduces to val_consistency when the
    # fallback weights are zero
    v_lce = float(np.mean(lce)) if lce else 0.0
    val_obj = (t.consist_weight * v_cons + t.var_weight * v_var
               + t.cov_weight * v_cov - t.loop_ce_weight * v_lce)
    return {"val_consistency": v_cons, "val_consist_cos": -v_cons,
            "val_var": v_var, "val_cov": v_cov, "val_loop_ce": v_lce,
            "val_obj": val_obj, "val_ce": ce, "val_ppl": math.exp(min(ce, 20.0))}


def save_ckpt(path, model, opt, mcfg, tcfg, step, tokens_seen, best_val):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "model_cfg": asdict(mcfg), "train_cfg": asdict(tcfg),
                "step": step, "tokens_seen": tokens_seen, "best_val": best_val},
               path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--resume", default=None, help="checkpoint to resume from")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="override train config max_tokens (short probe runs)")
    args = ap.parse_args()

    mcfg, t = load_config(args.config)
    if args.max_tokens is not None:
        t.max_tokens = args.max_tokens
    out_dir = args.out_dir or os.path.join(
        "out", os.path.splitext(os.path.basename(args.config))[0])
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(args.config, os.path.join(out_dir, "config.json"))
    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        shutil.copy(tok_path, os.path.join(out_dir, "tokenizer.json"))

    torch.manual_seed(t.seed)
    np_rng = np.random.default_rng(t.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(t.seed)
        torch.set_float32_matmul_precision("high")

    train_bins = TokenBins.from_dir(args.data_dir, "train")
    val_bins = TokenBins.from_dir(args.data_dir, "val")

    model = SimLoop(mcfg).to(device)
    n_params = model.num_params()
    assert n_params <= 10_000_000, f"param budget exceeded: {n_params:,}"
    print(f"params: {n_params:,} | device: {device} | "
          f"train tokens on disk: {train_bins.total_tokens:,}")

    # Banner: the log must self-identify which experiment it is.
    name = os.path.splitext(os.path.basename(args.config))[0]
    pred = (f"MLP {mcfg.d_model}->{mcfg.predictor_hidden}->{mcfg.d_model}"
            if mcfg.predictor_hidden > 0 else "none (extra loop, g=f)")
    print(f"=== EXPERIMENT: {name} ===")
    print(f"  loss:      consist={t.consist_weight} ce={t.ce_weight} "
          f"var={t.var_weight} cov={t.cov_weight} "
          f"progress={t.progress_weight} (margin={t.progress_margin}, "
          f"alpha={t.progress_alpha})")
    if t.loop_ce_weight > 0:
        print(f"  loop_ce:   weight={t.loop_ce_weight} (MAXIMIZED) "
              f"mode={t.loop_ce_mode} tau={t.loop_ce_tau} "
              f"alpha={t.loop_ce_alpha} cap={t.loop_ce_cap}")
        if t.loop_ce_mode == "ce":
            print("  !! WARNING: loop_ce mode='ce' drove E4 to a constant-vector "
                  "collapse (H -> ln d while KL -> 0). Prefer mode='kl'.")
    if t.depth_schedule != "none":
        print(f"  schedule:  {t.depth_schedule} p={t.depth_schedule_power}"
              + (f" n0={t.depth_schedule_n0}" if t.depth_schedule == "hill" else ""))
        print("             " + "  ".join(f"n{k}:{depth_weights(k, t)[0]:.2f}"
                                          for k in range(1, min(t.K, 13))))
        cross = next((k for k in range(1, 1000)
                      if depth_weights(k, t)[0] < 0.5), None)
        print(f"             repulsion dominates for n < {cross} "
              f"(crossover at n={cross})")
    print(f"  predictor: {pred}")
    print(f"  augment:   {mcfg.aug_mode} (p={mcfg.dropout})" + (
        "  <- noise once at the embedding, loop deterministic"
        if mcfg.aug_mode == "input" else
        "   <- noise resampled inside every loop application"))
    if t.all_steps:
        print(f"  loops:     K={t.K} | loss at EVERY step n in "
              f"[{t.n_min},{t.K - 1}] ({t.K - t.n_min} terms), gradients "
              f"averaged | budget {t.max_tokens:,} tokens")
    else:
        print(f"  loops:     K={t.K} pairs n in [{t.n_min},{t.K - 1}] "
              f"power={t.pair_power} | budget {t.max_tokens:,} tokens")
    # Batch collapse (all tokens -> one direction, E1's step-21 failure) is
    # only guarded by cross-TOKEN terms. loop_ce and progress are per-token
    # across depth, so they do not count here.
    batch_guard = (t.var_weight > 0 or t.cov_weight > 0
                   or mcfg.predictor_hidden > 0 or t.ce_weight > 0)
    depth_guard = t.progress_weight > 0 or t.loop_ce_weight > 0
    print(f"  guards:    batch-collapse={'yes' if batch_guard else 'NO'} "
          f"| depth/idempotence={'yes' if depth_guard else 'NO'}")
    if not batch_guard:
        print("  !! WARNING: nothing guards BATCH collapse (all tokens -> one "
              "direction), which is how E1 failed by step ~21.")
        print("  !! loop_ce/progress are per-token across depth and do not "
              "prevent it. Set var_weight/cov_weight if std_ratio falls.")
    print("=" * (len(name) + 20), flush=True)

    pred_ids = ({id(p) for p in model.predictor.parameters()}
                if model.predictor is not None else set())
    body = [p for p in model.parameters() if id(p) not in pred_ids]
    groups = [{"params": [p for p in body if p.dim() >= 2],
               "weight_decay": t.weight_decay, "const_lr": False},
              {"params": [p for p in body if p.dim() < 2],
               "weight_decay": 0.0, "const_lr": False}]
    if pred_ids:
        # SimSiam: predictor tracks a moving target -> constant lr, no decay
        groups.append({"params": list(model.predictor.parameters()),
                       "weight_decay": 0.0, "const_lr": True})
    opt = torch.optim.AdamW(groups, lr=t.lr, betas=(t.beta1, t.beta2),
                            fused=device.type == "cuda")

    tokens_per_step = t.batch_size * t.seq_len * t.grad_accum
    total_steps = t.max_tokens // tokens_per_step
    step, tokens_seen, best_val = 0, 0, float("inf")

    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, tokens_seen = ck["step"], ck["tokens_seen"]
        best_val = ck.get("best_val", float("inf"))
        print(f"resumed at step {step}, {tokens_seen:,} tokens")

    def lr_at(s):
        if s < t.warmup_steps:
            return t.lr * (s + 1) / t.warmup_steps
        prog = (s - t.warmup_steps) / max(1, total_steps - t.warmup_steps)
        min_lr = t.lr * t.min_lr_ratio
        return min_lr + 0.5 * (t.lr - min_lr) * (1 + math.cos(math.pi * min(prog, 1.0)))

    autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda" else contextlib.nullcontext())
    log_f = open(os.path.join(out_dir, "log.jsonl"), "a")
    model.train()
    t0 = time.time()

    while tokens_seen < t.max_tokens:
        lr = lr_at(step)
        warm = min(1.0, (step + 1) / t.warmup_steps)
        for g in opt.param_groups:
            g["lr"] = t.lr * warm if g.get("const_lr") else lr
        n = None if t.all_steps else sample_pair_depth(np_rng, t)
        need_diag = step % t.log_every == 0
        opt.zero_grad(set_to_none=True)
        parts_acc, diag = {}, None
        for micro in range(t.grad_accum):
            x, y = train_bins.sample(np_rng, t.batch_size, t.seq_len)
            x, y = x.to(device), y.to(device)
            with autocast:
                if t.all_steps:
                    loss, parts, d = loss_step_all(
                        model, x, y, t, need_diag=need_diag and micro == 0)
                else:
                    loss, parts, d = loss_step(model, x, y, t, n,
                                               need_diag=need_diag and micro == 0)
            (loss / t.grad_accum).backward()
            diag = d or diag
            for k, v in parts.items():
                parts_acc[k] = parts_acc.get(k, 0.0) + v.item() / t.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
        opt.step()
        tokens_seen += tokens_per_step
        step += 1

        if need_diag:
            # consist is a LOSS (negative cosine); log the cosine too so the
            # number reads in the natural direction: 1.0 = branches identical
            # = collapse, lower = genuine augmentation-induced disagreement.
            if "consist" in parts_acc:
                parts_acc["consist_cos"] = -parts_acc["consist"]
            if not t.all_steps:
                w_rep_l, w_cons_l = depth_weights(n, t)
                parts_acc["w_rep"], parts_acc["w_cons"] = w_rep_l, w_cons_l
                # what each term ACTUALLY contributes, post-weighting
                if "consist" in parts_acc:
                    parts_acc["c_consist"] = (t.consist_weight * w_cons_l
                                              * parts_acc["consist"])
                if "loop_ce" in parts_acc:
                    parts_acc["c_loop_ce"] = -(t.loop_ce_weight * w_rep_l
                                               * (t.loop_ce_alpha ** n)
                                               * parts_acc["loop_ce"])
            profile = (diag or {}).pop("profile", None)
            rec = {"step": step, "tokens": tokens_seen, "lr": lr,
                   "pair_n": "all" if t.all_steps else n,
                   "elapsed_s": round(time.time() - t0, 1), **parts_acc,
                   **{f"diag_{k}": v for k, v in (diag or {}).items()}}
            if profile:
                rec["profile"] = profile
            print(json.dumps(rec))
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()

        if step % t.eval_every == 0 or tokens_seen >= t.max_tokens:
            val = validate(model, val_bins, mcfg, t, device)
            rec = {"step": step, "tokens": tokens_seen, **val}
            print("VAL " + json.dumps(rec))
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            metric = val[t.best_metric]
            if metric < best_val:
                best_val = metric
                save_ckpt(os.path.join(out_dir, "best.pt"), model, opt, mcfg, t,
                          step, tokens_seen, best_val)

        if step % t.ckpt_every == 0 or tokens_seen >= t.max_tokens:
            save_ckpt(os.path.join(out_dir, "latest.pt"), model, opt, mcfg, t,
                      step, tokens_seen, best_val)

    save_ckpt(os.path.join(out_dir, "final.pt"), model, opt, mcfg, t,
              step, tokens_seen, best_val)
    print(f"done: {step} steps, {tokens_seen:,} tokens, best {t.best_metric}={best_val:.4f}")


if __name__ == "__main__":
    main()
