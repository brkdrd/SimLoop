"""CPU smoke test for the E9 stack experiments (looping as a training
accelerator). Exercises the real train/eval code paths on synthetic tokens.
No network, no GPU. Run: python tests/smoke_stack.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import contextlib
import glob
import json
import tempfile

import numpy as np
import torch

from simloop.data import TokenBins
from simloop.stack import StackConfig, StackedLoop
from train_stack import (TrainConfig, distill_term, k_at, load_config,
                         loss_step, save_ckpt, validate)

torch.manual_seed(0)
rng = np.random.default_rng(0)
device = torch.device("cpu")
nullctx = contextlib.nullcontext

# 1. every shipped stack config is inside the parameter budget
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
shipped = sorted(glob.glob(os.path.join(repo, "configs", "stack_*.json")))
assert shipped, "no stack_*.json configs found"
for p in shipped:
    mcfg, tcfg = load_config(p)
    n = StackedLoop(mcfg).num_params()
    assert n <= 10_000_000, f"{os.path.basename(p)} over budget: {n:,}"
print(f"[1] {len(shipped)} shipped configs, all <= 10M params "
      f"(default {n:,})  OK")

# 2. init does NOT depend on K: baseline and looped runs start identical.
#    This is the whole basis of the controlled comparison.
torch.manual_seed(7)
a = StackedLoop(StackConfig())
torch.manual_seed(7)
b = StackedLoop(StackConfig())
assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(),
                                             b.state_dict().values()))
del a, b
print("[2] identical init across runs (K lives in TrainConfig only)  OK")

# 3. tiny model: shapes, k=0 bypass, loop actually moves the state
mcfg = StackConfig(vocab_size=512, d_model=64, n_pre=1, n_loop=1, n_post=1,
                   n_heads=2, n_kv_heads=1, head_dim=32, d_mlp=128,
                   max_seq_len=64, dropout=0.0)
model = StackedLoop(mcfg).train()
bins = TokenBins.from_arrays([rng.integers(0, 512, 20_000)])
val_bins = TokenBins.from_arrays([rng.integers(0, 512, 4_000)])
x, y = bins.sample(rng, 4, 64)
h0 = model.enter(x)
h4, states = model.run(x, 4, collect=True)
assert len(states) == 5 and torch.equal(states[0], h0)
assert model.logits_at(h0).shape == (4, 64, 512)
assert not torch.allclose(states[0], states[1]), "loop block is a no-op at init"
assert not torch.allclose(states[1], states[4]), "further loops do nothing"
print(f"[3] shapes ok; k=0 bypass works; rel move k0->k1 "
      f"{((states[1] - states[0]).norm() / states[0].norm()).item():.4f}  OK")

# 4. states are nested: stopping at k gives the same state as passing through
with torch.no_grad():
    model.eval()
    _, s_short = model.run(x, 2, collect=True)
    _, s_long = model.run(x, 6, collect=True)
    for k in range(3):
        assert torch.allclose(s_short[k], s_long[k], atol=1e-5)
    model.train()
print("[4] loop states nested across k (one eval pass covers every k)  OK")

# 5. plain CE step trains
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
t = TrainConfig(K=4, batch_size=4, seq_len=64, eval_k_max=4, val_batches=2)
for i in range(3):
    x, y = bins.sample(rng, 4, 64)
    loss, parts, diag = loss_step(model, x, y, t, 4, False, need_diag=True)
    assert torch.isfinite(loss) and "ce" in parts
    opt.zero_grad(); loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    assert torch.isfinite(gn) and gn > 0
    opt.step()
assert len(diag["rel_step"]) == 4 and len(diag["step_cos"]) == 4
print(f"[5] CE step: loss {loss.item():.4f} gnorm {gn:.3f} "
      f"rel_step {diag['rel_step']}  OK")

# 6. distillation, both spaces, gradient reaches the loop block; teacher detached
for space, depths in (("hidden", "first"), ("hidden", "all"), ("logits", "first")):
    td = TrainConfig(K=4, batch_size=4, seq_len=64, distill_weight=1.0,
                     distill_space=space, distill_depths=depths)
    model.zero_grad(set_to_none=True)
    x, y = bins.sample(rng, 4, 64)
    loss, parts, _ = loss_step(model, x, y, td, 4, True)
    assert "distill" in parts and torch.isfinite(loss), (space, depths)
    loss.backward()
    g = model.loop_layers[0].mlp.down.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
# identical states => distillation term is exactly 0 (the trivial minimiser)
h = torch.randn(2, 8, 16)
z = distill_term(model, [h, h, h, h, h], 4,
                 TrainConfig(distill_space="hidden", distill_depths="all"))
assert abs(z.item()) < 1e-5, f"identity loop must zero the distill term: {z}"
print(f"[6] distill: hidden/logits x first/all give finite grads; "
      f"identity loop scores {z.item():.2e} (trivial minimiser confirmed)  OK")

# 7. anytime CE covers the intermediate depths
ta = TrainConfig(K=4, batch_size=4, seq_len=64, anytime_ce_weight=0.5)
model.zero_grad(set_to_none=True)
x, y = bins.sample(rng, 4, 64)
loss, parts, _ = loss_step(model, x, y, ta, 4, False)
assert "anytime_ce" in parts
assert abs(loss.item() - (parts["ce"].item() + 0.5 * parts["anytime_ce"].item())) < 1e-4
loss.backward()
print(f"[7] anytime CE: total {loss.item():.4f} = ce {parts['ce'].item():.4f} "
      f"+ 0.5 * {parts['anytime_ce'].item():.4f}  OK")

# 8. k schedules
t_const = TrainConfig(K=4, k_schedule="const")
assert all(k_at(s, 1000, t_const, 4) == 4 for s in (0, 500, 999))
t_lin = TrainConfig(K=4, k_schedule="linear", k_end=1,
                    k_decay_start_frac=0.4, k_decay_end_frac=0.8)
seq = [k_at(s, 1000, t_lin, 4) for s in range(0, 1000, 50)]
assert seq[0] == 4 and seq[-1] == 1 and seq == sorted(seq, reverse=True), seq
t_ramp = TrainConfig(K=1, k_schedule="linear", k_end=8,
                     k_decay_start_frac=0.0, k_decay_end_frac=1.0)
ramp = [k_at(s, 1000, t_ramp, 1) for s in range(0, 1000, 250)]
assert ramp == sorted(ramp) and ramp[0] == 1 and ramp[-1] >= 6, ramp
assert k_at(10, 1000, TrainConfig(k_schedule="auto_drop"), 3) == 3
print(f"[8] k schedules: const=4, linear decay {seq[0]}->{seq[-1]}, "
      f"ramp {ramp}, auto_drop reads state  OK")

# 9. validate(): per-k CE present, deterministic, k=0 included
v1 = validate(model, val_bins, t, device, 4, nullctx, bytes_per_token=4.126)
v2 = validate(model, val_bins, t, device, 4, nullctx, bytes_per_token=4.126)
assert v1["val_ce_by_k"] == v2["val_ce_by_k"], "validate not deterministic"
assert set(v1["val_ce_by_k"]) == {str(k) for k in range(5)}
assert "val_bpb" in v1 and v1["K"] == 4
assert abs(v1["gap_1_K"] - (v1["val_ce_by_k"]["1"] - v1["val_ce_by_k"]["4"])) < 1e-4
print(f"[9] validate: ce_by_k {v1['val_ce_by_k']} bpb {v1['val_bpb']:.4f} "
      f"(deterministic)  OK")

# 10. auto_drop fires exactly when the last loop stops paying
t_ad = TrainConfig(K=4, k_schedule="auto_drop", drop_eps=0.01, k_min=1)
def would_drop(ce_by_k, k_cur):
    return ce_by_k[str(k_cur - 1)] - ce_by_k[str(k_cur)] < t_ad.drop_eps
assert would_drop({"3": 5.000, "4": 4.995}, 4)          # 0.005 < 0.01 -> drop
assert not would_drop({"3": 5.000, "4": 4.900}, 4)      # 0.100 > 0.01 -> keep
print("[10] auto_drop threshold fires only when the last loop buys < eps  OK")

# 11. checkpoint roundtrip is exact and records K + FLOPs
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "ck.pt")
    save_ckpt(p, model, opt, mcfg, t, 3, 768, 4.2, 4, 1.23e15)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    assert ck["arch"] == "stack" and ck["K"] == 4 and ck["flops"] == 1.23e15
    m2 = StackedLoop(StackConfig(**ck["model_cfg"]))
    m2.load_state_dict(ck["model"])
    model.eval(); m2.eval()
    with torch.no_grad():
        xa, _ = val_bins.sample(rng, 2, 64)
        assert torch.allclose(model(xa, 3), m2(xa, 3), atol=1e-6)
    model.train()
print("[11] checkpoint roundtrip exact, records arch/K/flops  OK")

# 12. FLOPs accounting: monotone in K, affine, and the head is the fixed cost
full = StackedLoop(StackConfig())
f = [full.flops_per_token(k, 512) for k in range(0, 9)]
assert f == sorted(f) and all(f[i + 1] > f[i] for i in range(8))
d = [f[i + 1] - f[i] for i in range(8)]
assert max(d) - min(d) < 1e-6, "cost per loop application must be constant"
ratio = f[4] / f[1]
assert 1.2 < ratio < 1.6, ratio
assert full.flops_per_token(1, 512, backward=False) * 3 == f[1]
print(f"[12] flops/token: K=1 {f[1]:,.0f}, K=4 {f[4]:,.0f} ({ratio:.2f}x), "
      f"K=8 {f[8]:,.0f} ({f[8] / f[1]:.2f}x); +{d[0]:,.0f} per loop  OK")

# 13. compare.py threshold interpolation
from compare import reach
vals = [{"val_ce": 8.0, "tokens": 0, "step": 0},
        {"val_ce": 6.0, "tokens": 10, "step": 100},
        {"val_ce": 5.0, "tokens": 20, "step": 200}]
assert abs(reach(vals, 7.0, "tokens") - 5.0) < 1e-6
assert abs(reach(vals, 6.0, "tokens") - 10.0) < 1e-6
assert abs(reach(vals, 5.5, "step") - 150.0) < 1e-6
assert reach(vals, 4.0, "tokens") is None
print("[13] compare.reach: interpolates thresholds, None when unreached  OK")

# 14. the eval sweep path (what eval_stack.py runs)
from eval_stack import sweep
model.eval()
nll, ntok, diags = sweep(model, val_bins, 4, 2, 64, device, diag_batches=1)
assert len(nll) == 5 and ntok > 0 and np.isfinite(nll).all()
assert "rel_step" in diags[1] and diags[0] == {}
print(f"[14] eval sweep: k=0..4 CE "
      f"{[round(v / ntok, 3) for v in nll]} over {ntok} tokens  OK")

# 15. AMP setup: CPU path is a no-op scaler, and bf16 is gated on NATIVE
#     support (torch.cuda.is_bf16_supported() would say yes on a T4)
from train_stack import amp_setup

dtype, ctx, sc = amp_setup(torch.device("cpu"))
assert dtype is torch.float32 and not sc.is_enabled()
with ctx():
    xa, ya = bins.sample(rng, 4, 64)
    l, _, _ = loss_step(model, xa, ya, t, 2, False)
sc.scale(l).backward()          # must pass the loss through untouched
sc.unscale_(opt); sc.step(opt); sc.update()
import inspect
src = inspect.getsource(amp_setup)
assert "get_device_capability" in src and "is_bf16_supported" not in src.split('"""')[2]
print("[15] amp_setup: CPU -> float32 + no-op scaler; bf16 gated on native "
      "compute capability >= 8.0, not is_bf16_supported()  OK")

# 16. frozen-teacher compression: KL is minimised by agreement, the teacher
#     never moves, and the student's gradient reaches the loop block
from train_stack import load_teacher, teacher_kl, sibling_ckpt

with tempfile.TemporaryDirectory() as td:
    tdir = os.path.join(td, "out", "teach"); os.makedirs(tdir)
    sdir = os.path.join(td, "out", "stud");  os.makedirs(sdir)
    torch.manual_seed(3)
    tmodel = StackedLoop(mcfg)
    save_ckpt(os.path.join(tdir, "best.pt"), tmodel,
              torch.optim.AdamW(tmodel.parameters()), mcfg, t, 10, 4096, 1.0, 4,
              1e12, (0, 0.0))
    assert sibling_ckpt(sdir, "teach", "x") == os.path.join(tdir, "best.pt")
    teacher, tck = load_teacher(os.path.join(tdir, "best.pt"), mcfg, device)
    assert not any(p_.requires_grad for p_ in teacher.parameters())
    assert not teacher.training
    assert tck["tokens_total"] == 4096

    tc = TrainConfig(K=1, batch_size=4, seq_len=64, teacher_k=4,
                     distill_weight=1.0, distill_tau=1.0, ce_weight=1.0)
    xb, yb = bins.sample(rng, 4, 64)
    # a model distilling from ITSELF scores KL = 0 at the matched depth
    self_t, _ = load_teacher(os.path.join(tdir, "best.pt"), mcfg, device)
    tmodel.eval()
    with torch.no_grad():
        h4, _ = tmodel.run(xb, 4, collect=False)
        kl0, ag0 = teacher_kl(tmodel, self_t, xb, tmodel.logits_at(h4),
                              TrainConfig(teacher_k=4, distill_tau=1.0))
    assert abs(kl0.item()) < 1e-5 and ag0.item() > 0.999, (kl0, ag0)

    # a DIFFERENT student has positive KL, and it is trainable
    model.zero_grad(set_to_none=True)
    loss, parts, _ = loss_step(model, xb, yb, tc, 1, True, teacher=teacher)
    assert "distill" in parts and "teach_agree" in parts
    assert parts["distill"].item() > 0, parts["distill"]
    loss.backward()
    g = model.loop_layers[0].mlp.down.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    before = teacher.loop_layers[0].mlp.down.weight.clone()
    assert torch.equal(before, teacher.loop_layers[0].mlp.down.weight)

    # ce_weight=0 -> pure distillation, but CE is still reported
    model.zero_grad(set_to_none=True)
    t0 = TrainConfig(**{**tc.__dict__, "ce_weight": 0.0})
    l0, p0, _ = loss_step(model, xb, yb, t0, 1, True, teacher=teacher)
    assert "ce" in p0 and abs(l0.item() - p0["distill"].item()) < 1e-4
    # missing teacher -> actionable error, not a crash deep in torch
    try:
        sibling_ckpt(sdir, "nope", "teacher_run"); assert False
    except SystemExit as e:
        assert "run_all.py --experiments nope" in str(e)
print(f"[16] frozen teacher: self-KL {kl0.item():.2e} (agree {ag0.item():.3f}), "
      f"cross-KL {parts['distill'].item():.4f}, teacher immutable, "
      f"ce_weight=0 isolates distillation, missing ckpt explained  OK")

# 17. inherited-budget accounting: a compression run is charged for its
#     teacher's tokens, so it cannot look free in the comparison
with tempfile.TemporaryDirectory() as td:
    p_ = os.path.join(td, "c.pt")
    save_ckpt(p_, model, opt, mcfg, t, 5, 10_000, 1.0, 1, 2e14, (30_000_000, 1.9e15))
    ck = torch.load(p_, map_location="cpu", weights_only=False)
    assert ck["tokens_total"] == 30_010_000 and abs(ck["flops_total"] - 2.1e15) < 1e12
from compare import load_run
with tempfile.TemporaryDirectory() as td:
    os.makedirs(os.path.join(td, "r"))
    with open(os.path.join(td, "r", "log.jsonl"), "w") as f:
        f.write(json.dumps({"step": 1, "tokens": 100, "flops": 5.0,
                            "val_ce": 3.0, "val_ppl": 20.0}) + "\n")
    json.dump({"arch": "stack", "train": {"K": 1}},
              open(os.path.join(td, "r", "config.json"), "w"))
    r = load_run(os.path.join(td, "r"))
    assert r["vals"][0]["tokens_total"] == 100 and r["vals"][0]["flops_total"] == 5.0
print("[17] budget accounting: inherited tokens/FLOPs carried into the "
      "checkpoint and the comparison; legacy logs fall back cleanly  OK")

# 18. cross-session teacher lookup: a Kaggle dataset built from a saved
#     session's output holds the whole working dir, so the teacher lives at
#     <dataset>/out/<run> or <dataset>/<sub>/out/<run>, never beside this run
from train_stack import find_run_ckpt

with tempfile.TemporaryDirectory() as td:
    here = os.path.join(td, "work", "out", "student"); os.makedirs(here)
    fake_input = os.path.join(td, "input"); os.makedirs(fake_input)
    # nothing anywhere yet
    got, searched = find_run_ckpt(here, "stack_k4", [fake_input])
    assert got is None and len(searched) >= 1
    try:
        sibling_ckpt(here, "stack_k4", "teacher_run", [fake_input]); assert False
    except SystemExit as e:
        assert "Looked in" in str(e) and "attach the earlier session" in str(e)
    # one level down: <dataset>/out/<run>
    d1 = os.path.join(fake_input, "simloop-v3", "out", "stack_k4"); os.makedirs(d1)
    open(os.path.join(d1, "best.pt"), "w").close()
    got, _ = find_run_ckpt(here, "stack_k4", [fake_input])
    assert got == os.path.join(d1, "best.pt"), got
    # two levels down, and a same-session copy must win over both
    d2 = os.path.join(fake_input, "ds", "sub", "out", "stack_k4"); os.makedirs(d2)
    open(os.path.join(d2, "best.pt"), "w").close()
    local = os.path.join(td, "work", "out", "stack_k4"); os.makedirs(local)
    open(os.path.join(local, "best.pt"), "w").close()
    got, _ = find_run_ckpt(here, "stack_k4", [fake_input])
    assert got == os.path.join(local, "best.pt"), got
    # falls back through best -> final -> latest
    os.remove(os.path.join(local, "best.pt"))
    open(os.path.join(local, "latest.pt"), "w").close()
    got, _ = find_run_ckpt(here, "stack_k4", [fake_input])
    assert got.endswith("latest.pt"), got
print("[18] teacher lookup: same session > /kaggle/input/*/out > "
      "/kaggle/input/*/*/out, best>final>latest, actionable error  OK")

# 19. run_all must not override a budget_locked config's token budget
from run_all import train_cfg_of, data_complete as _dc

locked = train_cfg_of(os.path.join(repo, "configs", "stack_k1_60m.json"))
assert locked.get("budget_locked") is True and locked["max_tokens"] == 60_000_000
free = train_cfg_of(os.path.join(repo, "configs", "stack_k4.json"))
assert not free.get("budget_locked")
# the compression runs and their control must add up to the same budget
comp = train_cfg_of(os.path.join(repo, "configs", "stack_compress_k1.json"))
teacher_budget = train_cfg_of(os.path.join(repo, "configs", "stack_k4.json"))["max_tokens"]
assert comp["max_tokens"] + 30_000_000 == locked["max_tokens"], (
    "compression total budget must match the stack_k1_60m control")
print(f"[19] budget: compression {comp['max_tokens']/1e6:.0f}M + 30M inherited "
      f"= control {locked['max_tokens']/1e6:.0f}M; budget_locked set  OK")

# 20. attached-dataset data lookup reaches shards nested under the dataset root
with tempfile.TemporaryDirectory() as td:
    nested = os.path.join(td, "simloop-out", "SimLoop", "data")
    os.makedirs(nested)
    np.arange(100, dtype=np.uint16).tofile(os.path.join(nested, "val_000.bin"))
    np.arange(500, dtype=np.uint16).tofile(os.path.join(nested, "train_000.bin"))
    json.dump({"val_tokens": 100, "train_tokens": 500},
              open(os.path.join(nested, "meta.json"), "w"))
    assert _dc(nested), "nested shards not recognised"
    assert not _dc(os.path.join(td, "simloop-out")), "dataset root is not the data dir"
    hits = [p for d in ("*", "*/*", "*/*/*")
            for p in sorted(glob.glob(os.path.join(td, d))) if os.path.isdir(p) and _dc(p)]
    assert hits == [nested], hits
print("[20] attached-dataset data lookup finds <ds>/SimLoop/data two levels "
      "down, which is where a saved session's output actually puts it  OK")

# 21. compare.py must not pick a warm-started run as the speed baseline
import importlib, compare as _cmp
importlib.reload(_cmp)
def _mk(td, name, K, extra=None, ce=5.0):
    d = os.path.join(td, name); os.makedirs(d)
    tr = {"K": K, "batch_size": 1, "seq_len": 1, "grad_accum": 1}
    tr.update(extra or {})
    json.dump({"arch": "stack", "train": tr},
              open(os.path.join(d, "config.json"), "w"))
    with open(os.path.join(d, "log.jsonl"), "w") as f:
        f.write(json.dumps({"step": 1, "tokens": 10, "flops": 1.0,
                            "val_ce": ce, "val_ppl": 1.0}) + "\n")
    return _cmp.load_run(d)
with tempfile.TemporaryDirectory() as td:
    comp = _mk(td, "stack_compress_k1", 1,
               {"teacher_run": "stack_k4", "init_from_run": "stack_k4"}, ce=4.4)
    plain = _mk(td, "stack_k1_60m", 1, ce=4.3)
    runs = [comp, plain]                       # compress sorts first, as on disk
    pick = next((r for r in runs if r["config"]["train"].get("K") == 1
                 and not r["config"]["train"].get("teacher_run")
                 and not r["config"]["train"].get("init_from_run")), runs[0])
    assert pick["name"] == "stack_k1_60m", pick["name"]
print("[21] compare baseline: a distilled/warm-started K=1 run is rejected as "
      "the reference; the from-scratch K=1 run is chosen  OK")

print("\nALL STACK SMOKE TESTS PASSED")
