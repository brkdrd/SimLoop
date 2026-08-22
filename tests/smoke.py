"""CPU smoke test: exercises the real train/eval code paths on synthetic
tokens. No network, no GPU. Run: python tests/smoke.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import torch

from simloop.data import TokenBins
from simloop.model import SimLoop, SimLoopConfig
from train import TrainConfig, loss_step, sample_pair_depth, validate, save_ckpt

torch.manual_seed(0)
rng = np.random.default_rng(0)
device = torch.device("cpu")

# 1. default config respects the parameter budget
default_model = SimLoop(SimLoopConfig())
n = default_model.num_params()
assert n <= 10_000_000, f"over budget: {n:,}"
print(f"[1] default config params: {n:,} <= 10M  OK")
del default_model

# 2. tiny model, synthetic data
mcfg = SimLoopConfig(vocab_size=512, d_model=64, n_layers=2, n_heads=2,
                     n_kv_heads=1, head_dim=32, d_mlp=128, max_seq_len=64,
                     dropout=0.1)
t = TrainConfig(K=6, n_min=1, batch_size=4, seq_len=64, grad_checkpoint=True,
                val_batches=2)
model = SimLoop(mcfg).train()
bins = TokenBins.from_arrays([rng.integers(0, 512, 20_000)])
val_bins = TokenBins.from_arrays([rng.integers(0, 512, 2_000)])

# 3. pair depth sampling in range and weighted
ns = [sample_pair_depth(rng, t) for _ in range(500)]
assert min(ns) >= t.n_min and max(ns) <= t.K - 1
assert np.mean(ns) > (t.n_min + t.K - 1) / 2 - 0.5, "later-depth weighting missing"
print(f"[3] pair depths in [{min(ns)}, {max(ns)}], mean {np.mean(ns):.2f}  OK")

# 4. a few real optimizer steps, phase-1 loss (consistency only)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
for i in range(4):
    x, y = bins.sample(rng, t.batch_size, t.seq_len)
    n_pair = sample_pair_depth(rng, t)
    loss, parts, diag = loss_step(model, x, y, t, n_pair, need_diag=True)
    assert torch.isfinite(loss), f"non-finite loss at step {i}"
    opt.zero_grad()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    assert torch.isfinite(gn) and gn > 0, "no gradient signal"
    opt.step()
    print(f"[4] step {i}: n={n_pair} consist={parts['consist'].item():+.4f} "
          f"gnorm={gn:.3f} std_ratio={diag['std_ratio']:.3f} "
          f"erank={diag['erank']:.1f} rel_step={diag['rel_step']:.3f}")

# 5. all optional loss terms exercised
t_full = TrainConfig(K=6, batch_size=4, seq_len=64, ce_weight=1.0,
                     var_weight=1.0, cov_weight=0.04, progress_weight=1.0,
                     progress_alpha=0.9, grad_checkpoint=False)
x, y = bins.sample(rng, 4, 64)
loss, parts, _ = loss_step(model, x, y, t_full, 3)
assert {"consist", "ce", "var", "cov", "progress"} <= set(parts)
assert torch.isfinite(loss)
loss.backward()
print(f"[5] full loss parts: " +
      " ".join(f"{k}={v.item():.3f}" for k, v in parts.items()) + "  OK")

# 6. validate() runs and is deterministic across calls
v1 = validate(model, val_bins, mcfg, t, device)
v2 = validate(model, val_bins, mcfg, t, device)
assert abs(v1["val_consistency"] - v2["val_consistency"]) < 1e-6, "val RNG not fixed"
print(f"[6] validate: consistency={v1['val_consistency']:+.4f} "
      f"ppl={v1['val_ppl']:.1f} (deterministic)  OK")

# 7. checkpoint roundtrip preserves the function
ckpt_path = os.path.join(os.environ.get("SMOKE_TMP", "/tmp"), "smoke_ckpt.pt")
save_ckpt(ckpt_path, model, opt, mcfg, t, 4, 1024, v1["val_consistency"])
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model2 = SimLoop(SimLoopConfig(**ck["model_cfg"]))
model2.load_state_dict(ck["model"])
model.eval(), model2.eval()
x, _ = val_bins.sample(rng, 2, 64)
with torch.no_grad():
    za, _ = model.forward_loops(model.embed(x), 6)
    zb, _ = model2.forward_loops(model2.embed(x), 6)
assert torch.allclose(model.logits(za), model2.logits(zb), atol=1e-6)
os.remove(ckpt_path)
print("[7] checkpoint roundtrip exact  OK")

# 8. eval-style streaming sweep: per-k nll finite, states nested across k
with torch.no_grad():
    x, y = next(val_bins.sequential_batches(2, 64))
    z = model.embed(x)
    for k in range(6):
        z = model.step(z)
        lg = model.logits(z)
        ce = torch.nn.functional.cross_entropy(
            lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        assert torch.isfinite(ce)
print("[8] per-k eval sweep finite  OK")

# 9. constant-memory shard writer: sharding, token cap, byte-exact roundtrip
import tempfile

from prepare_data import ShardWriter, encode_stream

with tempfile.TemporaryDirectory() as td:
    w = ShardWriter(td, "train", shard_tokens=1000, max_tokens=2500)
    stream = rng.integers(0, 60_000, 4000)
    for chunk in np.array_split(stream, 13):   # uneven adds spanning shards
        w.add(chunk.tolist())
    w.close()
    assert w.done and w.total == 2500
    parts = [np.fromfile(os.path.join(td, f"train_{i:03d}.bin"), dtype=np.uint16)
             for i in range(3)]
    assert [len(p) for p in parts] == [1000, 1000, 500]
    assert np.array_equal(np.concatenate(parts), stream[:2500].astype(np.uint16))

    class FakeTok:  # id per char; enough to exercise encode_stream
        def encode_batch(self, texts):
            class E:
                def __init__(s, t): s.ids = [ord(c) % 256 for c in t]
            return [E(t) for t in texts]

    w2 = ShardWriter(td, "val", shard_tokens=10_000)
    nb = encode_stream(FakeTok(), ["ab", "cde", "f"], w2, eot=255,
                       batch_docs=2, count_bytes=True)
    w2.close()
    assert nb == 6 and w2.total == 9  # 6 chars + 3 EOTs
    out = np.fromfile(os.path.join(td, "val_000.bin"), dtype=np.uint16)
    assert out.tolist() == [97, 98, 255, 99, 100, 101, 255, 102, 255]
print("[9] shard writer: caps, sharding, byte-exact roundtrip  OK")

# 10. MLP predictor path: budget, asymmetric routing, train-only
from simloop.model import PredictorMLP

full = SimLoop(SimLoopConfig(predictor_hidden=96))
assert full.num_params() <= 10_000_000, f"over budget with predictor: {full.num_params():,}"
del full
mp = SimLoopConfig(vocab_size=512, d_model=64, n_layers=2, n_heads=2,
                   n_kv_heads=1, head_dim=32, d_mlp=128, max_seq_len=64,
                   dropout=0.1, predictor_hidden=16)
mpred = SimLoop(mp).train()
x, y = bins.sample(rng, 4, 64)
loss, parts, _ = loss_step(mpred, x, y, TrainConfig(K=6, batch_size=4, seq_len=64), 3)
assert torch.isfinite(loss)
loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all()
           for p in mpred.predictor.parameters()), "predictor got no gradient"
mpred.eval()
with torch.no_grad():
    z, _ = mpred.forward_loops(mpred.embed(x), 3)
    _ = mpred.logits(z)  # inference path never touches the predictor
v = validate(mpred, val_bins, mp, TrainConfig(K=6, batch_size=4, seq_len=64,
                                              val_batches=2), device)
assert all(np.isfinite(list(v.values())).tolist())
print(f"[10] MLP predictor: consist={parts['consist'].item():+.4f}, "
      f"val_obj={v['val_obj']:+.4f}, budget w/ h: "
      f"{SimLoop(SimLoopConfig(predictor_hidden=96)).num_params():,}  OK")

# 11. data_complete(): accepts a valid dir, rejects every partial state
from run_all import data_complete

with tempfile.TemporaryDirectory() as td:
    assert not data_complete(td), "empty dir accepted"
    np.arange(100, dtype=np.uint16).tofile(os.path.join(td, "val_000.bin"))
    np.arange(500, dtype=np.uint16).tofile(os.path.join(td, "train_000.bin"))
    assert not data_complete(td), "missing meta.json accepted"
    meta = {"val_tokens": 100, "train_tokens": 500}
    json.dump(meta, open(os.path.join(td, "meta.json"), "w"))
    assert data_complete(td), "valid dir rejected"
    # meta/disk mismatch = prep died midway through the train shards
    json.dump({"val_tokens": 100, "train_tokens": 999}, open(os.path.join(td, "meta.json"), "w"))
    assert not data_complete(td), "token-count mismatch accepted"
    json.dump(meta, open(os.path.join(td, "meta.json"), "w"))
    os.remove(os.path.join(td, "val_000.bin"))
    assert not data_complete(td), "missing val shard accepted"
print("[11] data_complete: rejects empty/no-meta/mismatch/no-val, accepts valid  OK")

# 12. loop_ce: maximized (raises loss when states converge), CE=H+KL, kl mode
from simloop.losses import loop_ce as _loop_ce

t_lce = TrainConfig(K=6, batch_size=4, seq_len=64, consist_weight=1.0,
                    loop_ce_weight=0.1, grad_checkpoint=False)
model.train()
x, y = bins.sample(rng, 4, 64)
loss, parts, _ = loss_step(model, x, y, t_lce, 3)
assert {"consist", "loop_ce", "loop_ce_h", "loop_ce_kl"} <= set(parts)
ce_v, h_v, kl_v = (parts[k].item() for k in ("loop_ce", "loop_ce_h", "loop_ce_kl"))
assert abs(ce_v - (h_v + kl_v)) < 1e-4, "CE != H + KL"
# maximization: identical states (KL=0) must give a HIGHER loss than distinct ones
a = torch.randn(2, 8, 32)
b = torch.randn(2, 8, 32)
same, _, kl_same = _loop_ce(a, a)
diff, _, kl_diff = _loop_ce(a, b)
assert kl_same.item() < 1e-5 < kl_diff.item(), (kl_same, kl_diff)
assert (-0.1 * same).item() > (-0.1 * diff).item(), "converged states not penalized"
kl_only, _, _ = _loop_ce(a, b, mode="kl")
assert abs(kl_only.item() - kl_diff.item()) < 1e-5, "kl mode != KL component"
loss.backward()
print(f"[12] loop_ce: CE={ce_v:.4f} = H={h_v:.4f} + KL={kl_v:.4f}; "
      f"KL(same)={kl_same.item():.2e} < KL(diff)={kl_diff.item():.3f}; kl mode OK")

# 13. depth schedule: endpoints, monotonicity, scale-freeness, wiring
from train import depth_weights

t_sched = TrainConfig(K=6, batch_size=4, seq_len=64, consist_weight=1.0,
                      loop_ce_weight=0.2, depth_schedule="power",
                      depth_schedule_power=1.0, grad_checkpoint=False)
r1, c1 = depth_weights(1, t_sched)
assert (r1, c1) == (1.0, 0.0), "n=1 must be pure repulsion"
prev_r = 1.0
for n in range(2, 200):
    r, c = depth_weights(n, t_sched)
    assert 0.0 <= r < prev_r and abs(r + c - 1.0) < 1e-12, (n, r, c)
    prev_r = r
assert depth_weights(1_000_000, t_sched)[0] < 1e-5, "repulsion must -> 0"
# scale-free: ratio independent of n (an exponential would fail this)
ratios = [depth_weights(2 * n, t_sched)[0] / depth_weights(n, t_sched)[0]
          for n in (1, 4, 16, 64, 256)]
assert max(ratios) - min(ratios) < 1e-12, ratios
assert depth_weights(3, TrainConfig())[0] == 1.0, "schedule must default off"
# wiring: at n=1 consistency is switched off entirely (no second branch)
model.train()
x, y = bins.sample(rng, 4, 64)
_, p1, _ = loss_step(model, x, y, t_sched, 1)
_, p4, _ = loss_step(model, x, y, t_sched, 4)
assert "consist" not in p1 and "loop_ce" in p1, p1
assert "consist" in p4 and "loop_ce" in p4, p4
print(f"[13] depth schedule: n=1 rep/cons={r1:.2f}/{c1:.2f}, "
      f"n=16 {depth_weights(16, t_sched)[0]:.4f}/{depth_weights(16, t_sched)[1]:.4f}, "
      f"scale-free ratio={ratios[0]:.3f}, n=1 skips consistency  OK")

# 14. logkl mode: monotone, blows up at idempotence, saturates when far apart
a = torch.zeros(1, 1, 64)
vals = []
for s in (0.05, 0.2, 0.5, 1.0, 2.0):
    b = torch.zeros(1, 1, 64); b[0, 0, 0] = s
    v, _, kl = _loop_ce(a, b, mode="logkl")
    vals.append((kl.item(), -0.15 * v.item()))
kls = [k for k, _ in vals]
contribs = [c for _, c in vals]
assert kls == sorted(kls), "KL not monotone in separation"
assert contribs == sorted(contribs, reverse=True), "loss must fall as KL rises"
# near-idempotence must be expensive, and far more so than in linear kl mode
b0 = torch.zeros(1, 1, 64); b0[0, 0, 0] = 1e-3
v_log, _, kl0 = _loop_ce(a, b0, mode="logkl")
v_lin, _, _ = _loop_ce(a, b0, mode="kl")
assert -0.15 * v_log.item() > 100 * (0.15 * v_lin.item()), "logkl not better conditioned"
assert torch.isfinite(v_log), "logkl must stay finite at KL -> 0"
print(f"[14] logkl: KL {kls[0]:.2e}->{kls[-1]:.2e} gives contribution "
      f"{contribs[0]:.3f}->{contribs[-1]:.3f}; finite at KL=0  OK")

# 15. all-steps loss: covers every n, means the parts, matches single-step
from train import loss_step_all

mp2 = SimLoopConfig(vocab_size=512, d_model=64, n_layers=2, n_heads=2,
                    n_kv_heads=1, head_dim=32, d_mlp=128, max_seq_len=64,
                    dropout=0.0)                      # deterministic for equivalence
m_all = SimLoop(mp2).train()
t_all = TrainConfig(K=8, n_min=1, all_steps=True, batch_size=4, seq_len=64,
                    consist_weight=1.0, loop_ce_weight=0.15,
                    loop_ce_mode="logkl", var_weight=25.0, cov_weight=1.0,
                    depth_schedule="hill", depth_schedule_power=2.0,
                    depth_schedule_n0=6.0, grad_checkpoint=False)
x, y = bins.sample(rng, 4, 64)
loss_a, parts_a, diag_a = loss_step_all(m_all, x, y, t_all, need_diag=True)
assert torch.isfinite(loss_a)
prof = diag_a["profile"]
assert prof["n"] == list(range(1, 8)), prof["n"]
assert len(prof["std_ratio"]) == len(prof["w_rep"]) == 7
assert prof["w_rep"][0] > 0.5 > prof["w_rep"][-1], "schedule not applied per step"
loss_a.backward()
gn = torch.nn.utils.clip_grad_norm_(m_all.parameters(), 1e9)
assert torch.isfinite(gn) and gn > 0

# equivalence: restricted to a single n, all-steps == the single-step path
m_all.zero_grad(set_to_none=True)
t_one = TrainConfig(**{**t_all.__dict__, "n_min": 6})       # only n=6..7
t_single = TrainConfig(**{**t_all.__dict__, "all_steps": False})
l_all, _, _ = loss_step_all(m_all, x, y, TrainConfig(**{**t_all.__dict__,
                                                       "n_min": 7, "K": 8}))
l_one, _, _ = loss_step(m_all, x, y, t_single, 7)
assert abs(l_all.item() - l_one.item()) < 1e-4, (l_all.item(), l_one.item())
print(f"[15] all-steps: n={prof['n'][0]}..{prof['n'][-1]}, w_rep "
      f"{prof['w_rep'][0]:.2f}->{prof['w_rep'][-1]:.2f}, single-n equivalence "
      f"{l_all.item():.6f}=={l_one.item():.6f}  OK")

# 16. aug_mode: where the noise enters
base = dict(vocab_size=512, d_model=64, n_layers=2, n_heads=2, n_kv_heads=1,
            head_dim=32, d_mlp=128, max_seq_len=64, dropout=0.3)
xi, _ = bins.sample(rng, 4, 64)

m_loop = SimLoop(SimLoopConfig(**base, aug_mode="loop")).train()
a, b = m_loop.embed_aug(xi), m_loop.embed_aug(xi)
assert torch.allclose(a, b), "loop mode must not perturb the embedding"
r1, _ = m_loop.forward_loops(a, 3)
r2, _ = m_loop.forward_loops(a, 3)
assert not torch.allclose(r1, r2), "loop mode must be stochastic inside the loop"

m_in = SimLoop(SimLoopConfig(**base, aug_mode="input")).train()
a, b = m_in.embed_aug(xi), m_in.embed_aug(xi)
assert not torch.allclose(a, b), "input mode must perturb the embedding per branch"
r1, _ = m_in.forward_loops(a, 3)
r2, _ = m_in.forward_loops(a, 3)
assert torch.allclose(r1, r2), "input mode loop must be deterministic"
cos0 = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
assert 0.5 < cos0 < 0.999, f"branch separation at z0 implausible: {cos0}"
# and it trains
t_in = TrainConfig(K=5, n_min=1, all_steps=True, batch_size=4, seq_len=64,
                   consist_weight=1.0, loop_ce_weight=0.15,
                   loop_ce_mode="logkl", var_weight=25.0, cov_weight=1.0,
                   depth_schedule="hill", depth_schedule_power=2.0,
                   depth_schedule_n0=6.0, grad_checkpoint=False)
xb, yb = bins.sample(rng, 4, 64)
l, p_, d_ = loss_step_all(m_in, xb, yb, t_in, need_diag=True)
assert torch.isfinite(l) and "consist" in p_
l.backward()
print(f"[16] aug_mode: loop=embedding untouched+stochastic loop; "
      f"input=embedding perturbed (cos {cos0:.3f})+deterministic loop  OK")

print("\nALL SMOKE TESTS PASSED")
