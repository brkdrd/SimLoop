#!/usr/bin/env python
"""E9+: is a looped layer a TRAINING ACCELERATOR?

Objective is plain next-token cross-entropy at the training depth K. The
baseline (K=1) and the looped runs share parameters, initial values, data
order and seed; K is the only difference. Two optional terms implement the
two follow-on ideas:

  distill_weight  -- "train the first iteration to predict the output after
                     all the loops": D(h_1, sg(h_K)), stop-grad on the deep
                     side. Delayed by distill_start_frac, because switched on
                     from step 0 its global minimum is the loop block
                     becoming the IDENTITY, which is redundancy without ever
                     having been useful.
  anytime_ce      -- CE at every intermediate depth (deep supervision), which
                     is what makes an early exit legitimate.
  teacher_run     -- COMPRESSION phase: distil a FROZEN, already-saturated
                     checkpoint's depth-`teacher_k` predictions into this
                     model at depth K. This is the "once it saturates, train
                     it to do in one step what it was doing in four" test.
                     Frozen matters: with a live self-teacher the target can
                     be met by degrading the deep branch instead of improving
                     the shallow one, since the weights are shared.

k_schedule implements "the loops become redundant, so drop them":
  const      -- K fixed.
  linear     -- K interpolated from K to k_end over a fraction of the run
                (k_end < K anneals loops away; k_end > K ramps them up).
  auto_drop  -- at each eval, if val CE at K-1 is within drop_eps of val CE
                at K, the last loop is buying nothing: decrement K.

Every eval records val CE at EVERY k in [0, eval_k_max]. k=0 bypasses the
looped block entirely and is the control that separates "the loops were
compressed into one application" from "the loop learned to do nothing".
"""

import argparse
import contextlib
import glob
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
from simloop.losses import diagnostics, token_cos
from simloop.stack import StackConfig, StackedLoop


@dataclass
class TrainConfig:
    K: int = 4                       # loop applications at the start of training
    k_schedule: str = "const"        # const | linear | auto_drop
    k_end: int = 1                   # target K for "linear"
    k_decay_start_frac: float = 0.5  # linear: begin moving K here
    k_decay_end_frac: float = 0.9    # linear: reach k_end here
    k_min: int = 1                   # auto_drop floor
    drop_eps: float = 0.01           # auto_drop threshold, nats
    eval_k_max: int = 8              # val CE reported for k = 0..eval_k_max
    batch_size: int = 32
    grad_accum: int = 1
    seq_len: int = 512
    max_tokens: int = 100_000_000
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    ce_weight: float = 1.0           # 0 = pure distillation
    # Compression phase (all three are run NAMES resolved as siblings under
    # <work>/out/, so the same config works on Kaggle and locally).
    teacher_run: str = ""            # frozen teacher checkpoint's run name
    teacher_k: int = 0               # depth to read the teacher at (0 = its own K)
    init_from_run: str = ""          # start from this run's weights (fresh optimizer)
    distill_weight: float = 0.0
    distill_space: str = "hidden"    # hidden | logits
    distill_depths: str = "first"    # first | all
    distill_start_frac: float = 0.0  # fraction of the run before it switches on
    distill_tau: float = 1.0
    anytime_ce_weight: float = 0.0
    grad_checkpoint: bool = False
    budget_locked: bool = False      # run_all must not override max_tokens
    log_every: int = 20
    eval_every: int = 250
    val_batches: int = 24
    ckpt_every: int = 1000
    best_metric: str = "val_ce"      # lower is better
    seed: int = 1337


def load_config(path):
    with open(path) as f:
        d = json.load(f)
    if d.get("arch", "stack") != "stack":
        raise ValueError(f"{path} is not an arch=stack config")
    return StackConfig(**d["model"]), TrainConfig(**d["train"])


def k_at(step, total_steps, t: TrainConfig, k_state):
    """Loop count for this step. auto_drop is driven by validate(), so here it
    just reads the running value."""
    if t.k_schedule == "auto_drop":
        return k_state
    if t.k_schedule == "const":
        return t.K
    if t.k_schedule == "linear":
        s0 = t.k_decay_start_frac * total_steps
        s1 = max(t.k_decay_end_frac * total_steps, s0 + 1)
        frac = min(1.0, max(0.0, (step - s0) / (s1 - s0)))
        return int(round(t.K + frac * (t.k_end - t.K)))
    raise ValueError(f"unknown k_schedule: {t.k_schedule}")


def distill_term(model, states, K, t: TrainConfig):
    """Deep-to-shallow self-distillation. Teacher = depth K, detached."""
    srcs = [1] if t.distill_depths == "first" else list(range(1, K))
    srcs = [k for k in srcs if k < K]
    if not srcs:
        return None
    if t.distill_space == "hidden":
        tgt = states[K].detach()
        return sum(1.0 - token_cos(states[k], tgt) for k in srcs) / len(srcs)
    if t.distill_space == "logits":
        with torch.no_grad():
            V = model.cfg.vocab_size
            logp_t = F.log_softmax(
                model.logits_at(states[K]).reshape(-1, V).float() / t.distill_tau, -1)
        total = 0.0
        for k in srcs:
            logp_s = F.log_softmax(
                model.logits_at(states[k]).reshape(-1, model.cfg.vocab_size).float()
                / t.distill_tau, -1)
            # KL(teacher || student): target = teacher, input = student
            total = total + F.kl_div(logp_s, logp_t, log_target=True,
                                     reduction="batchmean")
        return total / len(srcs)
    raise ValueError(f"unknown distill_space: {t.distill_space}")


KAGGLE_INPUT = "/kaggle/input"


def find_run_ckpt(out_dir, run_name, search_roots=None):
    """Locate another run's checkpoint.

    Looks next to this run first (same session), then inside any attached
    Kaggle dataset. A Kaggle dataset built from a saved version's output
    contains the whole working directory, so the run sits at
    <dataset>/out/<run_name> or <dataset>/<subdir>/out/<run_name> -- which is
    the only way a teacher survives from one Kaggle session to the next.
    """
    cands = [os.path.join(os.path.dirname(os.path.abspath(out_dir)), run_name)]
    roots = [KAGGLE_INPUT] if search_roots is None else search_roots
    for root in roots:
        for depth in ("*", "*/*"):
            cands += sorted(glob.glob(os.path.join(root, depth, "out", run_name)))
    for d in cands:
        for name in ("best.pt", "final.pt", "latest.pt"):
            path = os.path.join(d, name)
            if os.path.exists(path):
                return path, cands
    return None, cands


def sibling_ckpt(out_dir, run_name, what, search_roots=None):
    path, searched = find_run_ckpt(out_dir, run_name, search_roots)
    if path is None:
        raise SystemExit(
            f"{what}: no checkpoint for run '{run_name}'. Looked in:\n  "
            + "\n  ".join(searched)
            + f"\n\nEither train it in this session first:\n"
            f"  python3 run_all.py --experiments {run_name}\n"
            f"or attach the earlier session's saved output as a Kaggle "
            f"dataset (it is picked up from /kaggle/input automatically).")
    return path


def load_teacher(path, mcfg, device):
    """Frozen teacher: eval mode, no grads, architecture must match."""
    ck = torch.load(path, map_location=device, weights_only=False)
    assert ck.get("arch") == "stack", f"{path} is not a stack checkpoint"
    tcfg = StackConfig(**ck["model_cfg"])
    assert asdict(tcfg) == asdict(mcfg), (
        "teacher architecture differs from the student's; distillation would "
        "not be comparing like with like")
    teacher = StackedLoop(tcfg).to(device)
    teacher.load_state_dict(ck["model"])
    teacher.eval()
    for prm in teacher.parameters():
        prm.requires_grad_(False)
    return teacher, ck


def teacher_kl(model, teacher, x, student_logits, t: TrainConfig):
    """KL(teacher@teacher_k || student@K) on the output distribution.

    "Match the predictions from itself" taken literally: the target is the
    saturated model's next-token distribution, not its hidden state. The T^2
    factor is Hinton's, so distill_weight means the same thing at any
    temperature.
    """
    V = model.cfg.vocab_size
    with torch.no_grad():
        th, _ = teacher.run(x, t.teacher_k, collect=False)
        logp_t = F.log_softmax(
            teacher.logits_at(th).reshape(-1, V).float() / t.distill_tau, -1)
    logp_s = F.log_softmax(
        student_logits.reshape(-1, V).float() / t.distill_tau, -1)
    kl = F.kl_div(logp_s, logp_t, log_target=True, reduction="batchmean")
    with torch.no_grad():
        agree = (logp_s.argmax(-1) == logp_t.argmax(-1)).float().mean()
    return kl * (t.distill_tau ** 2), agree


def loss_step(model, x, y, t: TrainConfig, K, distill_on, need_diag=False,
              teacher=None):
    V = model.cfg.vocab_size
    h, states = model.run(x, K, collect=True, grad_checkpoint=t.grad_checkpoint)
    logits = model.logits_at(h)
    # CE is always computed (it is the metric), but only enters the loss when
    # ce_weight > 0, so a pure-distillation ablation stays observable.
    ce = F.cross_entropy(logits.reshape(-1, V).float(), y.reshape(-1))
    parts = {"ce": ce.detach()}
    loss = t.ce_weight * ce if t.ce_weight > 0 else torch.zeros(
        (), device=x.device, dtype=torch.float32)

    if teacher is not None and distill_on and t.distill_weight > 0:
        kl, agree = teacher_kl(model, teacher, x, logits, t)
        parts["distill"] = kl.detach()
        parts["teach_agree"] = agree
        loss = loss + t.distill_weight * kl

    if t.anytime_ce_weight > 0 and K > 1:
        acc = 0.0
        for k in range(1, K):
            lg = model.logits_at(states[k])
            acc = acc + F.cross_entropy(lg.reshape(-1, V).float(), y.reshape(-1))
        anyt = acc / (K - 1)
        parts["anytime_ce"] = anyt.detach()
        loss = loss + t.anytime_ce_weight * anyt

    if teacher is None and distill_on and t.distill_weight > 0 and K > 1:
        d = distill_term(model, states, K, t)
        if d is not None:
            parts["distill"] = d.detach()
            loss = loss + t.distill_weight * d

    diag = None
    if need_diag:
        with torch.no_grad():
            per_k = [diagnostics(states[k - 1].detach(), states[k].detach())
                     for k in range(1, K + 1)]
        diag = {
            "rel_step": [round(d["rel_step"], 5) for d in per_k],
            "step_cos": [round(d["step_cos"], 5) for d in per_k],
            "state_norm": [round(d["state_norm"], 3) for d in per_k],
            "std_ratio": round(per_k[-1]["std_ratio"], 4) if per_k else None,
        }
    return loss, parts, diag


@torch.no_grad()
def validate(model, val_bins, t: TrainConfig, device, K_cur, amp_ctx,
             bytes_per_token=None):
    """val CE at every k in [0, eval_k_max], one streaming pass. Deterministic
    (eval mode, fixed sequential tiling)."""
    was_training = model.training
    model.eval()
    k_max = max(t.eval_k_max, K_cur)
    nll = np.zeros(k_max + 1, dtype=np.float64)
    ntok = 0
    for x, y in val_bins.sequential_batches(t.batch_size, t.seq_len, t.val_batches):
        x, y = x.to(device), y.to(device)
        with amp_ctx():
            h = model.enter(x)
            for k in range(k_max + 1):
                if k > 0:
                    h = model.loop_once(h)
                lg = model.logits_at(h)
                nll[k] += F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(),
                                          y.reshape(-1), reduction="sum").item()
        ntok += y.numel()
    model.train(was_training)
    ce = nll / max(ntok, 1)
    out = {"val_ce_by_k": {str(k): round(float(ce[k]), 5) for k in range(k_max + 1)},
           "val_ce": float(ce[K_cur]),
           "val_ppl": math.exp(min(float(ce[K_cur]), 20.0)),
           "val_tokens": ntok, "K": K_cur}
    if bytes_per_token:
        out["val_bpb"] = (float(ce[K_cur]) / math.log(2)) / bytes_per_token
    # the redundancy numbers the whole experiment is about
    out["gap_1_K"] = float(ce[1] - ce[K_cur]) if K_cur >= 1 else 0.0
    out["gap_last"] = float(ce[K_cur - 1] - ce[K_cur]) if K_cur >= 1 else 0.0
    out["gap_0_1"] = float(ce[0] - ce[1])
    return out


def amp_setup(device):
    """(dtype, autocast-factory, GradScaler) for this GPU.

    bf16 only where it is NATIVE (compute capability >= 8.0). Note that
    torch.cuda.is_bf16_supported() defaults to including_emulation=True and
    therefore returns True on a Kaggle T4 (sm_75), which would silently
    select an emulated bf16 path that is much slower than fp16 -- so the
    capability is checked directly. Everything before Ampere gets fp16 plus
    a loss scaler.

    GradScaler moved from torch.cuda.amp to torch.amp in torch 2.4; both
    spellings are accepted so the script runs on older Kaggle images.
    """
    if device.type != "cuda":
        return torch.float32, contextlib.nullcontext, _NullScaler()
    native_bf16 = torch.cuda.get_device_capability(device) >= (8, 0)
    dtype = torch.bfloat16 if native_bf16 else torch.float16
    ctx = lambda: torch.autocast("cuda", dtype=dtype)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=not native_bf16)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=not native_bf16)
    return dtype, ctx, scaler


class _NullScaler:
    """CPU stand-in: keeps the training loop free of `if scaler` branches."""

    def scale(self, loss):
        return loss

    def unscale_(self, opt):
        pass

    def step(self, opt):
        opt.step()

    def update(self):
        pass

    def is_enabled(self):
        return False


def save_ckpt(path, model, opt, mcfg, tcfg, step, tokens_seen, best_val, K_cur,
              flops, inherited=(0, 0.0)):
    torch.save({"arch": "stack", "model": model.state_dict(),
                "opt": opt.state_dict(), "model_cfg": asdict(mcfg),
                "train_cfg": asdict(tcfg), "step": step,
                "tokens_seen": tokens_seen, "best_val": best_val,
                "K": K_cur, "flops": flops,
                # data/compute this model inherited from a pretrained
                # checkpoint, so the 100M budget stays honestly accounted
                "inherited_tokens": inherited[0], "inherited_flops": inherited[1],
                "tokens_total": tokens_seen + inherited[0],
                "flops_total": flops + inherited[1]}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    args = ap.parse_args()

    mcfg, t = load_config(args.config)
    if args.max_tokens is not None:
        t.max_tokens = args.max_tokens
    name = os.path.splitext(os.path.basename(args.config))[0]
    out_dir = args.out_dir or os.path.join("out", name)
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

    meta_path = os.path.join(args.data_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    bpt = (meta["val_bytes"] / meta["val_tokens"]) if meta.get("val_tokens") else None

    train_bins = TokenBins.from_dir(args.data_dir, "train")
    val_bins = TokenBins.from_dir(args.data_dir, "val")

    model = StackedLoop(mcfg).to(device)
    n_params = model.num_params()
    assert n_params <= 10_000_000, f"param budget exceeded: {n_params:,}"

    # --- compression phase: inherit weights, attach a frozen teacher -----
    inherited_tokens, inherited_flops = 0, 0.0
    if t.init_from_run:
        src = sibling_ckpt(out_dir, t.init_from_run, "init_from_run")
        ck0 = torch.load(src, map_location=device, weights_only=False)
        model.load_state_dict(ck0["model"])
        inherited_tokens = ck0.get("tokens_total", ck0.get("tokens_seen", 0))
        inherited_flops = ck0.get("flops_total", ck0.get("flops", 0.0))
        print(f"[init] weights from {t.init_from_run} "
              f"(step {ck0.get('step')}, {inherited_tokens:,} tokens inherited)")
    teacher = None
    if t.teacher_run:
        tp = sibling_ckpt(out_dir, t.teacher_run, "teacher_run")
        teacher, tck = load_teacher(tp, mcfg, device)
        if t.teacher_k <= 0:
            t.teacher_k = tck.get("K") or tck.get("train_cfg", {}).get("K", 1)
        print(f"[teacher] frozen {t.teacher_run} at depth k={t.teacher_k} "
              f"(step {tck.get('step')}, {tck.get('tokens_seen', 0):,} tokens)")

    amp_dtype, amp_ctx, scaler = amp_setup(device)

    tokens_per_step = t.batch_size * t.seq_len * t.grad_accum
    total_steps = t.max_tokens // tokens_per_step

    print(f"=== EXPERIMENT: {name} (arch=stack) ===")
    print(f"  params:    {n_params:,} / 10,000,000")
    print(f"  shape:     {model.describe(t.K)}")
    print(f"  schedule:  k_schedule={t.k_schedule}" + (
        f" K {t.K} -> {t.k_end} over steps "
        f"{int(t.k_decay_start_frac * total_steps)}..{int(t.k_decay_end_frac * total_steps)}"
        if t.k_schedule == "linear" else
        f" (drop_eps={t.drop_eps} nats, floor k={t.k_min})"
        if t.k_schedule == "auto_drop" else f" K={t.K} fixed"))
    if teacher is not None:
        print(f"  MODE:      COMPRESSION - distil frozen {t.teacher_run}@k="
              f"{t.teacher_k} into this model at K={t.K}")
        print(f"             budget: {inherited_tokens/1e6:.1f}M tokens "
              f"inherited + {t.max_tokens/1e6:.1f}M here = "
              f"{(inherited_tokens + t.max_tokens)/1e6:.1f}M total")
    print(f"  loss:      ce={t.ce_weight} anytime_ce={t.anytime_ce_weight} "
          f"distill={t.distill_weight}" + (
              f" ({t.distill_space}, depths={t.distill_depths}, "
              f"starts at {t.distill_start_frac:.0%} of the run)"
              if t.distill_weight > 0 else ""))
    print(f"  budget:    {t.max_tokens:,} tokens = {total_steps} steps "
          f"x {tokens_per_step:,} tok/step")
    print(f"  flops/tok: {model.flops_per_token(t.K, t.seq_len):,.0f} (fwd+bwd)"
          f"  |  K=1 reference {model.flops_per_token(1, t.seq_len):,.0f} "
          f"(ratio {model.flops_per_token(t.K, t.seq_len) / model.flops_per_token(1, t.seq_len):.2f}x)")
    print(f"  amp:       {amp_dtype} (scaler={'on' if scaler.is_enabled() else 'off'})"
          f" | device {device}")
    if teacher is None and t.distill_weight > 0 and t.distill_start_frac == 0.0:
        print("  !! WARNING: distillation from step 0. Its global minimum is "
              "the loop block becoming the IDENTITY (h_1 == h_K for free). "
              "Watch rel_step and val CE at k=0.")
    print("=" * 60, flush=True)

    if teacher is not None:
        tv = validate(teacher, val_bins, t, device, t.teacher_k, amp_ctx, bpt)
        byk = tv["val_ce_by_k"]
        print(f"  TARGET:    teacher CE {byk[str(t.teacher_k)]:.4f} at k="
              f"{t.teacher_k} (ppl {math.exp(byk[str(t.teacher_k)]):.2f})"
              f"  <- the line to reach at K={t.K}")
        print(f"             teacher at k={t.K}: {byk.get(str(t.K), float('nan')):.4f}"
              f"  <- where the student starts if it inherited these weights")
        print(f"             student must close {byk.get(str(t.K), 0) - byk[str(t.teacher_k)]:+.4f} nats", flush=True)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": t.weight_decay},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=t.lr, betas=(t.beta1, t.beta2), fused=device.type == "cuda")

    step, tokens_seen, flops, best_val = 0, 0, 0.0, float("inf")
    k_state = t.K
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, tokens_seen = ck["step"], ck["tokens_seen"]
        best_val = ck.get("best_val", float("inf"))
        k_state = ck.get("K", t.K)
        flops = ck.get("flops", 0.0)
        print(f"resumed at step {step}, {tokens_seen:,} tokens, K={k_state}")

    def lr_at(s):
        if s < t.warmup_steps:
            return t.lr * (s + 1) / t.warmup_steps
        prog = (s - t.warmup_steps) / max(1, total_steps - t.warmup_steps)
        min_lr = t.lr * t.min_lr_ratio
        return min_lr + 0.5 * (t.lr - min_lr) * (1 + math.cos(math.pi * min(prog, 1.0)))

    log_f = open(os.path.join(out_dir, "log.jsonl"), "a")
    model.train()
    t0 = time.time()

    while tokens_seen < t.max_tokens:
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        K = k_at(step, total_steps, t, k_state)
        distill_on = (step >= t.distill_start_frac * total_steps)
        need_diag = step % t.log_every == 0
        opt.zero_grad(set_to_none=True)
        parts_acc, diag = {}, None
        for micro in range(t.grad_accum):
            x, y = train_bins.sample(np_rng, t.batch_size, t.seq_len)
            x, y = x.to(device), y.to(device)
            with amp_ctx():
                loss, parts, d = loss_step(model, x, y, t, K, distill_on,
                                           need_diag=need_diag and micro == 0,
                                           teacher=teacher)
            scaler.scale(loss / t.grad_accum).backward()
            diag = d or diag
            for k_, v in parts.items():
                parts_acc[k_] = parts_acc.get(k_, 0.0) + v.item() / t.grad_accum
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
        scaler.step(opt)
        scaler.update()
        tokens_seen += tokens_per_step
        flops += model.flops_per_token(K, t.seq_len) * tokens_per_step
        step += 1

        if need_diag:
            rec = {"step": step, "tokens": tokens_seen, "lr": round(lr, 6),
                   "K": K, "elapsed_s": round(time.time() - t0, 1),
                   "flops": flops, "tokens_total": tokens_seen + inherited_tokens,
                   "flops_total": flops + inherited_flops,
                   "gnorm": round(float(gnorm), 4),
                   **{k_: round(v, 5) for k_, v in parts_acc.items()},
                   **({"diag": diag} if diag else {})}
            print(json.dumps(rec))
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()

        if step % t.eval_every == 0 or tokens_seen >= t.max_tokens:
            val = validate(model, val_bins, t, device, K, amp_ctx, bpt)
            # "the extra loops stopped changing the output -> drop them"
            dropped = None
            if t.k_schedule == "auto_drop" and k_state > t.k_min:
                ce_k = val["val_ce_by_k"]
                if ce_k[str(k_state - 1)] - ce_k[str(k_state)] < t.drop_eps:
                    k_state -= 1
                    dropped = k_state
            rec = {"step": step, "tokens": tokens_seen,
                   "elapsed_s": round(time.time() - t0, 1), "flops": flops,
                   "tokens_total": tokens_seen + inherited_tokens,
                   "flops_total": flops + inherited_flops, **val}
            if dropped is not None:
                rec["k_dropped_to"] = dropped
            print("VAL " + json.dumps(rec))
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            if dropped is not None:
                print(f"  -> loop {dropped + 1} bought < {t.drop_eps} nats; "
                      f"training continues at K={dropped}", flush=True)
            if val[t.best_metric] < best_val:
                best_val = val[t.best_metric]
                save_ckpt(os.path.join(out_dir, "best.pt"), model, opt, mcfg, t,
                          step, tokens_seen, best_val, K, flops,
                          (inherited_tokens, inherited_flops))

        if step % t.ckpt_every == 0 or tokens_seen >= t.max_tokens:
            save_ckpt(os.path.join(out_dir, "latest.pt"), model, opt, mcfg, t,
                      step, tokens_seen, best_val, K, flops,
                      (inherited_tokens, inherited_flops))

    save_ckpt(os.path.join(out_dir, "final.pt"), model, opt, mcfg, t, step,
              tokens_seen, best_val, k_state, flops,
              (inherited_tokens, inherited_flops))
    print(f"done: {step} steps, {tokens_seen:,} tokens, "
          f"{flops:.3e} FLOPs, {time.time() - t0:.0f}s, "
          f"best {t.best_metric}={best_val:.4f}")


if __name__ == "__main__":
    main()
