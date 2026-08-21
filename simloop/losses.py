"""Loss terms and collapse/progress diagnostics for SimLoop.

Active in phase 1: consistency_loss only. The VICReg-style variance/covariance
terms and the anti-fixed-point progress hinge are the pre-agreed fallback if
representation collapse shows up — wired into the trainer but weighted 0.0 by
default.
"""

import torch
import torch.nn.functional as F


def token_cos(a, b):
    """Mean per-token cosine similarity between [B, T, d] states."""
    a = F.normalize(a.float(), dim=-1)
    b = F.normalize(b.float(), dim=-1)
    return (a * b).sum(-1).mean()


def consistency_loss(za, zb):
    """SimSiam-style symmetric negative cosine at MATCHED depth, per token.

    za, zb: post-RMSNorm states of the two dropout branches at the same loop
    depth n+1 (branch reaching it via its own extra loop application).
    Stop-grad on the target side of each term; gradient flows through the
    other branch's full trajectory including its last ("predictor") loop.
    """
    return -0.5 * token_cos(za, zb.detach()) - 0.5 * token_cos(zb, za.detach())


def variance_loss(z, target_std=1.0):
    """VICReg variance hinge over (B*T) token states: per-dim std >= target."""
    z = z.float().reshape(-1, z.shape[-1])
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    return F.relu(target_std - std).mean()


def covariance_loss(z):
    """VICReg covariance penalty: decorrelate dimensions."""
    z = z.float().reshape(-1, z.shape[-1])
    n, d = z.shape
    z = z - z.mean(0)
    cov = (z.T @ z) / max(n - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return (off ** 2).sum() / d


def progress_loss(z_prev, z_next, margin=0.5):
    """Anti-fixed-point hinge: each loop must move the (post-norm) state by at
    least `margin` in sqrt(d)-normalized L2. Bounded (hinge), so it cannot
    reward explosion. Weighted per loop index by alpha**n in the trainer
    (the user's abstraction schedule)."""
    d = z_prev.shape[-1]
    step = (z_next.float() - z_prev.float()).norm(dim=-1) / d ** 0.5
    return F.relu(margin - step).mean()


def loop_ce(z_prev, z_next, tau=1.0, mode="ce", cap=0.0):
    """Cross-entropy between consecutive loop states, treated as
    distributions over the feature dimension (softmax at temperature tau).

    Returns (value, H, KL). mode="ce" -> CE = H(p_n) + KL(p_n||p_{n+1});
    "kl" -> the divergence alone; "logkl" -> log KL (recommended: KL spans
    ~1e-6..1, so a linear weight is either negligible or explosive). The caller MAXIMIZES this
    (subtracts it from the loss): consecutive states should stay distinct,
    which is anti-idempotent by construction — unlike a displacement hinge,
    a pure rotation does not satisfy it for free.

    WARNING (E4, measured): mode="ce" is actively harmful. H(p) is maximal
    exactly when the softmax is uniform, i.e. when z is a CONSTANT vector —
    which RMSNorm preserves and which is simultaneously total batch collapse
    and total idempotence. E4 drove H to 5.945/5.9506 (99.9% of ceiling)
    while KL fell to 6.7e-6 and std_ratio to 0.0099. Use mode="kl", which
    has no such degenerate maximum. `cap` saturates the maximization.
    """
    p = F.softmax(z_prev.float() / tau, dim=-1)
    logq = F.log_softmax(z_next.float() / tau, dim=-1)
    ce = -(p * logq).sum(-1).mean()
    h = -(p * p.clamp_min(1e-12).log()).sum(-1).mean()
    kl = ce - h
    if mode == "ce":
        val = ce
    elif mode == "kl":
        val = kl
    elif mode == "logkl":
        # log KL is the well-conditioned form: the gradient d/dKL = 1/KL
        # blows up exactly as the loop approaches idempotence (KL -> 0) and
        # saturates once the states are already far apart, so a single
        # weight works across the whole 1e-6..1 range KL actually spans.
        val = torch.log(kl.clamp_min(1e-8))
    else:
        raise ValueError(f"unknown loop_ce mode: {mode}")
    if cap > 0:
        # saturate: "keep states at least this far apart", not "as far as
        # possible". Prevents the maximization from inflating state norms.
        val = torch.clamp(val, max=cap)
    return val, h.detach(), kl.detach()


@torch.no_grad()
def diagnostics(z_prev, z_next, max_rows=4096):
    """Collapse / progress detectors on post-norm states at depths n, n+1.

    std_ratio: mean per-dim std of L2-normalized states, scaled by sqrt(d).
               ~1.0 healthy; -> 0 means SimSiam-style collapse.
    erank:     entropy-based effective rank of the (subsampled) state matrix.
    step_cos / rel_step: how much loop n+1 actually moved the state.
    """
    d = z_next.shape[-1]
    flat = z_next.float().reshape(-1, d)
    if flat.shape[0] > max_rows:
        idx = torch.randperm(flat.shape[0], device=flat.device)[:max_rows]
        flat = flat[idx]
    unit = F.normalize(flat, dim=-1)
    std_ratio = (unit.std(0).mean() * d ** 0.5).item()
    c = flat - flat.mean(0)
    s = torch.linalg.svdvals(c)
    p = (s ** 2) / (s ** 2).sum().clamp_min(1e-12)
    erank = torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item()
    step_cos = token_cos(z_prev, z_next).item()
    rel_step = ((z_next.float() - z_prev.float()).norm(dim=-1)
                / (z_prev.float().norm(dim=-1) + 1e-8)).mean().item()
    return {"std_ratio": std_ratio, "erank": erank, "step_cos": step_cos,
            "rel_step": rel_step, "state_norm": flat.norm(dim=-1).mean().item()}
