"""SimLoop model: Qwen3-style looped transformer.

A single block of cfg.n_layers transformer layers (pre-RMSNorm, RoPE, SwiGLU,
GQA, QK-norm) is applied K times to the embedded input. Input/output
embeddings are tied. Dropout inside the block doubles as the stochastic
augmentation for the siamese consistency objective: two forward passes of the
same input in train mode give two "views" (SimCSE-style).

Loop states are exposed via forward_loops(..., collect=True) so a future
early-exit head can read intermediate states.
"""

from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class SimLoopConfig:
    vocab_size: int = 16384
    d_model: int = 384
    n_layers: int = 2       # layers inside the looped block
    n_heads: int = 6
    n_kv_heads: int = 2     # GQA
    head_dim: int = 64
    d_mlp: int = 1024
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    dropout: float = 0.1    # the augmentation for the siamese objective
    # Where the augmentation noise enters:
    #   "input" - dropout applied ONCE to the embedding, per branch; the
    #             loop itself is deterministic. Branch divergence is then a
    #             fixed input perturbation, so consistency across depth
    #             measures whether the loop CONTRACTS it.
    #   "loop"  - standard transformer dropout inside every layer, resampled
    #             at every loop application. Divergence accumulates with
    #             depth and contraction cannot be measured.
    aug_mode: str = "loop"
    norm_eps: float = 1e-6
    predictor_hidden: int = 0  # >0: SimSiam-style MLP predictor (train-only)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def _rope_tables(head_dim, max_len, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, head_dim/2]
    return freqs.cos(), freqs.sin()


def _apply_rope(x, cos, sin):
    # x: [B, H, T, hd]; cos/sin: [max_T, hd/2]
    T = x.shape[-2]
    cos = cos[:T].view(1, 1, T, -1)
    sin = sin[:T].view(1, 1, T, -1)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.n_kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)  # Qwen3 QK-norm
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.n_heads, self.hd))
        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv, self.hd))
        v = self.v_proj(x).view(B, T, self.n_kv, self.hd)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B, H, T, hd]
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        rep = self.n_heads // self.n_kv
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        o = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_mlp, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_mlp, bias=False)
        self.down = nn.Linear(cfg.d_mlp, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_attn = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ln_mlp = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin):
        x = x + self.drop(self.attn(self.ln_attn(x), cos, sin))
        x = x + self.drop(self.mlp(self.ln_mlp(x)))
        return x


class PredictorMLP(nn.Module):
    """SimSiam-style bottleneck predictor h, applied to post-norm states.
    Training-time only — discarded at inference, exactly like SimSiam's h.
    Restores the predictor asymmetry the extra-loop predictor lacks (g=f)."""

    def __init__(self, d_model, hidden):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden)
        self.ln = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.ln(self.fc1(x))))


class SimLoop(nn.Module):
    def __init__(self, cfg: SimLoopConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # input mode: noise lives at the embedding, the loop is deterministic
        loop_cfg = replace(cfg, dropout=0.0) if cfg.aug_mode == "input" else cfg
        self.in_drop = nn.Dropout(cfg.dropout if cfg.aug_mode == "input" else 0.0)
        self.layers = nn.ModuleList(Layer(loop_cfg) for _ in range(cfg.n_layers))
        self.norm_out = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.predictor = (PredictorMLP(cfg.d_model, cfg.predictor_hidden)
                          if cfg.predictor_hidden > 0 else None)
        cos, sin = _rope_tables(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def embed_aug(self, x):
        """Embedded input with the branch augmentation applied. Call once PER
        BRANCH so each draws its own mask. A no-op unless aug_mode="input",
        so aug_mode="loop" behaves exactly as before."""
        return self.in_drop(self.embed(x))

    def step(self, z):
        """One loop iteration: the whole block applied once."""
        for layer in self.layers:
            z = layer(z, self.rope_cos, self.rope_sin)
        return z

    def forward_loops(self, z0, n_steps, grad_checkpoint=False, collect=False):
        """Apply the block n_steps times.

        Returns (z_final, states); states = [z0, z1, ..., z_n] if collect,
        else None. Checkpointing preserves RNG state, so recomputed dropout
        masks match the original forward.
        """
        states = [z0] if collect else None
        z = z0
        for _ in range(n_steps):
            if grad_checkpoint and self.training and torch.is_grad_enabled():
                z = checkpoint(self.step, z, use_reentrant=False)
            else:
                z = self.step(z)
            if collect:
                states.append(z)
        return z, states

    def post(self, z):
        """Final RMSNorm — the space where consistency is matched (per token)
        and where the LM head reads."""
        return self.norm_out(z)

    def logits(self, z):
        return F.linear(self.post(z), self.embed.weight)  # tied head

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
