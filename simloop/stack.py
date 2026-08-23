"""SimLoop-Stack (E9+): an ordinary Qwen3-style transformer stack in which
ONE middle block is applied K times (weight-tied); every other layer is a
plain unlooped layer.

    embed -> [pre layers] -> ( loop block ) x K -> [post layers] -> norm -> tied head

This is deliberately NOT the phase-1 SimLoop architecture (`simloop/model.py`,
where every layer lives inside the loop and there is no readout stack). It is
kept as a separate class so every phase-1 result stays bit-reproducible.

The point of the arrangement is that K is the ONLY thing that differs between
the baseline and the looped run: same parameters, same initial values (init
draws do not depend on K), same data order. So any difference in the learning
curve is attributable to the extra loop applications and nothing else.

Two properties the experiment depends on:

* k = 0 is a real forward pass. `enter()` -> `readout()` skips the looped
  block entirely, so "the loops stopped mattering" can be told apart from
  "the loop learned to be the identity" (the trivial minimiser of any
  deep-to-shallow distillation term).
* Weight tying means one checkpoint can be evaluated at any k, including k
  larger than the K it was trained at.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from simloop.model import RMSNorm, Layer, _rope_tables


@dataclass
class StackConfig:
    vocab_size: int = 16384
    d_model: int = 384
    n_pre: int = 1          # unlooped layers before the loop
    n_loop: int = 1         # layers inside the looped (weight-tied) block
    n_post: int = 1         # unlooped layers after the loop
    n_heads: int = 6
    n_kv_heads: int = 2     # GQA
    head_dim: int = 64
    d_mlp: int = 720        # 1.875x d_model: the largest that fits 3 blocks
                            # + a tied 16k embedding under the 10M cap
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    dropout: float = 0.0    # 0: <1 epoch of FineWeb, and it would confound K
    norm_eps: float = 1e-6
    init_std: float = 0.02
    # Scale residual-branch output init by 1/sqrt(2*depth). depth counts
    # PARAMETER blocks, not loop applications, on purpose: making it depend
    # on K would give the baseline and the looped run different initial
    # weights and destroy the controlled comparison.
    scale_resid_init: bool = True


class StackedLoop(nn.Module):
    def __init__(self, cfg: StackConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pre_layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.n_pre))
        self.loop_layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.n_loop))
        self.post_layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.n_post))
        self.norm_out = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = _rope_tables(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    # ---------------------------------------------------------------- init
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=self.cfg.init_std)
        if not self.cfg.scale_resid_init:
            return
        depth = self.cfg.n_pre + self.cfg.n_loop + self.cfg.n_post
        std = self.cfg.init_std / math.sqrt(2.0 * depth)
        for layer in self.all_layers():
            nn.init.normal_(layer.attn.o_proj.weight, std=std)
            nn.init.normal_(layer.mlp.down.weight, std=std)

    def all_layers(self):
        return list(self.pre_layers) + list(self.loop_layers) + list(self.post_layers)

    # ------------------------------------------------------------- forward
    def enter(self, x):
        """Token ids -> the state that enters the looped block (k = 0)."""
        h = self.embed(x)
        for layer in self.pre_layers:
            h = layer(h, self.rope_cos, self.rope_sin)
        return h

    def loop_once(self, h):
        """One application of the looped block."""
        for layer in self.loop_layers:
            h = layer(h, self.rope_cos, self.rope_sin)
        return h

    def readout(self, h):
        """Loop-exit state -> final normalised hidden state."""
        for layer in self.post_layers:
            h = layer(h, self.rope_cos, self.rope_sin)
        return self.norm_out(h)

    def logits_at(self, h):
        """Logits from a loop-exit state at ANY k (tied head)."""
        return F.linear(self.readout(h), self.embed.weight)

    def run(self, x, K, collect=True, grad_checkpoint=False):
        """Returns (h_K, states) with states = [h_0, h_1, ..., h_K], h_k the
        loop-exit state after k applications. Collecting is free: autograd
        already holds these tensors."""
        h = self.enter(x)
        states = [h] if collect else None
        for _ in range(K):
            if grad_checkpoint and self.training and torch.is_grad_enabled():
                h = checkpoint(self.loop_once, h, use_reentrant=False)
            else:
                h = self.loop_once(h)
            if collect:
                states.append(h)
        return h, states

    def forward(self, x, K):
        h, _ = self.run(x, K, collect=False)
        return self.logits_at(h)

    # --------------------------------------------------------------- meta
    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def flops_per_token(self, K, seq_len=None, backward=True):
        """Analytic FLOPs/token. Matmuls counted as 2*params (multiply+add);
        attention scores counted causally (half the full T x T grid).
        backward=True applies the usual 3x (fwd + bwd ~ 2x fwd)."""
        c = self.cfg
        seq_len = seq_len or c.max_seq_len
        qo = 2 * c.d_model * c.n_heads * c.head_dim          # q_proj + o_proj
        kv = 2 * c.d_model * c.n_kv_heads * c.head_dim       # k_proj + v_proj
        mlp = 3 * c.d_model * c.d_mlp                        # gate + up + down
        per_layer = 2 * (qo + kv + mlp) + 2 * seq_len * c.n_heads * c.head_dim
        n_applied = c.n_pre + K * c.n_loop + c.n_post
        head = 2 * c.d_model * c.vocab_size
        f = n_applied * per_layer + head
        return f * (3 if backward else 1)

    def describe(self, K):
        c = self.cfg
        return (f"{c.n_pre}pre + {c.n_loop}loop x K={K} + {c.n_post}post "
                f"= {c.n_pre + K * c.n_loop + c.n_post} layer applications, "
                f"{c.n_pre + c.n_loop + c.n_post} parameter blocks, "
                f"d_model={c.d_model} d_mlp={c.d_mlp} vocab={c.vocab_size}")
