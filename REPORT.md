# SimLoop — looped transformers under a 10M-parameter / 100M-token budget

**Part I — submission summary.** Part II is the full experiment log.
**Русское резюме: [`REPORT.ru.md`](REPORT.ru.md)** — суть, финальная архитектура, аргументация и границы применимости.

| deliverable | where |
|---|---|
| code (training + evaluation) | this repository |
| report | this file — Part I summary, Part II every experiment |
| **best checkpoint** | **[huggingface.co/brkdrd/simloop](https://huggingface.co/brkdrd/simloop)** |

The published checkpoint is 9,962,496 parameters trained on 60,014,592
FineWeb tokens, scoring **CE 4.3966 / perplexity 81.17 / 1.5374 bits-per-byte**
on the held-out validation split of 1,539,584 tokens. The unigram reference on
that same split is perplexity 1896.10 / 2.6392 bpb.

> **STATUS.** Final. All results are from 30M- and 60M-token runs; the 100M
> token allowance was not fully spent, and that is recorded as a limitation
> (§8) rather than papered over. Every number below was measured — nothing is
> extrapolated, and §9 lists precisely which follow-up runs would strengthen
> which claim.

---

## Contents

**Part I — submission**

- [0. Summary](#0-summary)
- [1. Constraints, and how each was respected](#1-constraints-and-how-each-was-respected)
- [2. Final architecture](#2-final-architecture)
- [3. Results](#3-results)
- [3b. The central finding: looped depth is compressible](#3b-the-central-finding-looped-depth-is-compressible)
- [4. What we claim, and what we do not](#4-what-we-claim-and-what-we-do-not)
- [5. Why this design, and what it was built to make measurable](#5-why-this-design-and-what-it-was-built-to-make-measurable)
- [6. Does this work at larger scale?](#6-does-this-work-at-larger-scale)
- [7. Reproduction](#7-reproduction)
- [8. Limitations](#8-limitations)
- [9. What further testing is needed](#9-what-further-testing-is-needed)

**Part II — every experiment, including the failures**

- [E1: `phase1_ssl` — pure loop-consistency pretraining](#e1-phase1ssl-pure-loop-consistency-pretraining)
- [E2: `phase1b_vicreg` — consistency + VICReg + progress hinge](#e2-phase1bvicreg-consistency-vicreg-progress-hinge)
- [E4: `phase1d_loopce` — consistency + maximized loop cross-entropy](#e4-phase1dloopce-consistency-maximized-loop-cross-entropy)
- [E5: `phase1e_sched` — depth-scheduled repulsion vs consistency](#e5-phase1esched-depth-scheduled-repulsion-vs-consistency)
- [E6: `phase1f_guarded` — the scheduled design, with the guard that works](#e6-phase1fguarded-the-scheduled-design-with-the-guard-that-works)
- [E7: `phase2_allsteps` — full-trajectory gradients, crossover-controlled schedule](#e7-phase2allsteps-full-trajectory-gradients-crossover-controlled-schedule)
- [E8: `phase2_inputaug` — augmentation at the input, deterministic loop](#e8-phase2inputaug-augmentation-at-the-input-deterministic-loop)
- [E9: `stack_k*` — is a looped layer a TRAINING ACCELERATOR?](#e9-stackk-is-a-looped-layer-a-training-accelerator)
- [E10: `stack_compress_*` — can one application do what four were doing?](#e10-stackcompress-can-one-application-do-what-four-were-doing)

## 0. Summary

The task asks for a looped transformer whose perplexity is driven down by
using *many* loops, and notes that existing methods saturate past a handful.
We reproduced that saturation, then asked **why** it happens, and found an
answer:

> **A looped block's K-step computation is not irreducibly deep. It can be
> absorbed into a single application of the same weights.**

Concretely (E10): take a saturated K=4 model, **freeze** it, and train it to
reproduce its own depth-4 output distribution using **one** application. The
0.5928-nat gap between its depth-1 and depth-4 predictions closes completely,
and the student ends *past* its teacher by 0.0908 nats. Nothing about the
depth-4 function required four steps to express.

This reframes what recurrence is buying. **It buys optimisation, not
expressivity** — a shorter path to a function that one application of the same
layer can already represent. And it explains saturation directly: if K steps
collapse into 1, there is no reason for step K+1 to pay.

### The three results, in the order they were found

1. **No local dissimilarity objective can force loop progress (E1–E8).** We
   designed a SimSiam-style cross-view objective to contract nuisance
   directions without contracting the task trajectory. It failed three times
   in three different ways, and the pattern generalises: every term that
   measures how *different* consecutive loop states are admits an orbit that
   satisfies it perfectly while computing nothing — a pure rotation, a
   constant vector, a period-3 limit cycle. An anti-idempotence objective has
   to be anchored to the task, which is only definable once a task loss
   exists.

2. **Looping saturates at K≈2, and the saturation is measurable (E9).** With a
   design in which `K` is the *only* difference between runs — same
   parameters, bit-identical initial weights, same data order — looping is
   worth +0.0230 nats at matched parameters and tokens, is *harmful* early in
   training, and loses per FLOP. K=4 buys −0.0009 nats over K=2.

3. **Looped depth is compressible (E10).** Above. This is the finding the
   report is built around, and the one that explains (1) and (2).

### What is not yet established

The compression result is **one measurement, at one depth, at one scale**, and
the compression run consumed 30M tokens of extra data alongside the teacher's
signal. Section 9 lists the controls that would separate "the teacher taught
it" from "the extra data taught it", the most important of which
(`ce_weight = 0`, pure distillation with no labels at all) is configured and
not yet run. **The claim in this report is deliberately limited to what those
numbers support**, and the practical recipe built on it does *not*
win — §4.

## 1. Constraints, and how each was respected

| constraint | required | actual | where verified |
|---|---|---|---|
| parameters | ≤ 10M incl. embeddings | **9,962,496** | asserted at train start; smoke test [1] over every shipped config |
| training tokens | ≤ 100M | 60M max per model (under budget) | trainer stops at `max_tokens`; logged per step |
| data | FineWeb | `HuggingFaceFW/fineweb`, `sample-10BT` | `prepare_data.py` |
| objective | next-token prediction | causal CE | `train_stack.py` |
| base architecture | Qwen3, modified | RMSNorm, RoPE, SwiGLU, GQA, QK-norm | `simloop/model.py` |
| metric | val perplexity / bpb | both, always | `eval_stack.py` |

**Leakage.** The validation split is the first 2000 documents of the FineWeb
stream, held out *before* anything else is read: 1,539,803 tokens /
6,352,969 bytes / 4.126 bytes-per-token. Train is the disjoint remainder,
105M tokens on disk.

**Tokenizer trap.** Qwen3's 151,936-token vocabulary would put ~58M
parameters in the embedding alone at d_model=384 — 6x the entire budget. We
train a 16,384-token byte-level BPE on FineWeb and tie input/output
embeddings. Because perplexity is tokenizer-dependent, **bits-per-byte is
reported alongside every perplexity**, and both a uniform and a *unigram*
reference are computed on the same split (uniform 9.7041 nats; **unigram
7.5476 nats / ppl 1896.10 / bpb 2.6392** — the real line to beat).

**Determinism.** Fixed seed 1337, logged. E1 reproduced bit-identically
across three separate sessions.

---

## 2. Final architecture

```
tokens
  -> embedding (16,384 x 384, tied with the output head)
  -> 1 unlooped transformer layer
  -> ( 1 transformer layer ) applied K times      <- the loop, weight-tied
  -> 1 unlooped transformer layer
  -> RMSNorm -> tied LM head
```

| | |
|---|---|
| parameters | 9,962,496 |
| d_model / d_mlp | 384 / 720 |
| attention | 6 query heads, 2 KV heads (GQA), head_dim 64, QK-norm |
| positional | RoPE, θ = 10,000 |
| activation | SwiGLU |
| normalisation | pre-RMSNorm, ε = 1e-6 |
| context | 512 |
| dropout | 0.0 |
| **K (loop count)** | a **runtime knob, not a trained constant** — see below |

**K is not part of the architecture.** The looped block is weight-tied, so a
single checkpoint runs at any depth; §3 gives cross-entropy versus `k` for
every model trained. What *is* fixed, and what "the final architecture" means
here, is the three-block arrangement above.

### Why this form

- **Three parameter blocks is the minimum that makes the question well-posed.**
  A looped block needs a real encoder before it and a real readout after it;
  with the loop wired straight to the tied embedding (the phase-1 design in
  `simloop/model.py`) the loop's output space is pinned to the embedding
  space, which is one of the things that made E1–E8 hard to interpret.
- **`d_mlp = 720` is not a style choice**: it is the largest value for which
  three parameter blocks plus a tied 16k embedding fit under 10M.
- **A 16k vocabulary with tied input/output embeddings** is forced by the
  parameter cap — Qwen3's 151,936-token vocabulary would spend ~58M
  parameters on the embedding alone, six times the entire budget.
- **Dropout 0**: the runs are well under one epoch of FineWeb, and stochastic
  depth would confound the loop-count comparison.

### Which checkpoint is published, and why

The published checkpoint — **[huggingface.co/brkdrd/simloop](https://huggingface.co/brkdrd/simloop)** — is the
one with the **lowest validation cross-entropy** of everything trained, which
is the plain reading of "best checkpoint". At the budgets reached that is
`stack_k1_60m`: 60,014,592 tokens, optimum **k = 1**, and on the full
validation split **CE 4.3966 / ppl 81.17 / bpb 1.5374**.

Because the looped block is weight-tied, that single checkpoint can be run at
any depth; `eval_results.json` in the HF repo carries its cross-entropy at
every `k` from 0 to 12, and `load_example.py` there loads it in ten lines.

This deserves to be stated rather than hidden: **the best-scoring checkpoint
is not the most looped one.** At matched budget (30M tokens) k=2 does beat
k=1 by 0.0230 nats, so looping is not worthless; but doubling the data is
worth ten times that, and the 60M run was the one that got the data. §3b
explains why we think that ordering is structural rather than an accident of
this budget, and §9 names the run that would test it.

Residual-branch initialisation is scaled by `1/sqrt(2·depth)` where depth
counts **parameter blocks, not loop applications**. This is deliberate: making
init depend on K would give the baseline and the looped runs different
starting weights and destroy the controlled comparison that the entire E9
result rests on.

---

## 3. Results

Full validation split (1,539,584 tokens), single checkpoint evaluated at every
loop depth `k`:

| model | tokens | best k | CE | ppl | bpb |
|---|---|---|---|---|---|
| `stack_k1` (unlooped baseline) | 30M | 1 | 4.6284 | 102.35 | 1.6184 |
| `stack_k2` | 30M | 2 | 4.6060 | 100.08 | 1.6106 |
| `stack_k4` | 30M | 4 | 4.6072 | 100.21 | 1.6110 |
| unigram reference | — | — | 7.5476 | 1896.10 | 2.6392 |

At 60M tokens (validation subset, so not directly comparable to the rows
above, which are full-val):

| model | tokens | inference K | CE | ppl | bpb |
|---|---|---|---|---|---|
| **`stack_k1_60m`** (published) | **60M** | **1** | **4.3328** | **76.16** | **1.5150** |
| `stack_compress_k2` | 60M | 2 | 4.4370 | 84.52 | 1.5515 |
| `stack_compress_k1` | 60M | 1 | 4.4643 | 86.86 | 1.5611 |

On the **full** validation split (1,539,584 tokens) the published
`stack_k1_60m` scores **CE 4.3966 / ppl 81.17 / bpb 1.5374** — the subset
figures above run slightly optimistic, as they do for every row.

**The best-scoring model in the project is unlooped**, because it saw twice
the data. That is the honest state of the leaderboard and the reason the
remaining budget goes to tokens.

Loop-depth sweep of each checkpoint (CE at inference depth k):

| k | 0 | 1 | 2 | 3 | 4 | 5 | 8 | 12 |
|---|---|---|---|---|---|---|---|---|
| `stack_k1` | 5.4973 | **4.6284** | 4.8049 | 5.0987 | 5.3796 | 5.6316 | 6.2502 | 6.8393 |
| `stack_k2` | 5.7908 | 4.7876 | **4.6060** | 4.6752 | 4.8221 | 4.9940 | 5.4954 | 6.0350 |
| `stack_k4` | 6.1446 | 5.1792 | 4.7810 | 4.6401 | **4.6072** | 4.6307 | 4.8455 | 5.2062 |

Every model's optimum is exactly its training depth, with a clean U on either
side. **This is the saturation curve the task set out to defeat, measured in
our own setting.** It saturates by K≈2–4.

---

## 3b. The central finding: looped depth is compressible

### The experiment

`stack_k4` is trained to saturation at K=4. A **frozen copy** of it becomes a
teacher. A student, initialised from the same weights, is trained to reproduce
the teacher's **depth-4 output distribution** (KL, Hinton T² scaling) using
only **K=1** applications.

The teacher must be frozen, and this is the load-bearing design decision. With
a live self-teacher and a stop-grad — the obvious implementation — the
gradient is blocked through the target but *not* through the shared weights,
so the objective can be satisfied by **degrading the depth-4 branch toward the
shallow one** instead of lifting the shallow branch. The KL would fall and the
model would get worse. A frozen copy fixes the target at the saturated quality
and removes that escape route entirely.

### The result

| | CE | ppl |
|---|---|---|
| teacher at k=1 (where the student starts) | 5.1479 | 172.1 |
| teacher at k=4 (the target) | 4.5551 | 95.1 |
| **student at K=1, after compression** | **4.4643** | **86.9** |

The 0.5928-nat gap closes completely and the student ends 0.0908 nats *past*
the teacher. A single application of the block reproduces — and improves on —
what four applications were doing.

### Why this is the interesting result

It contradicts the natural reading of E9. There, the gap between depth-1 and
depth-4 predictions **grew** throughout training (0.127 → 0.593), which we
took as evidence that the deep computation was becoming progressively *less*
expressible in one step. **That inference was wrong.** The gap grew because
nothing in the objective was asking depth-1 to be good; CE was only ever
applied at depth K. Given an explicit target, depth-1 covers the distance.

It also gives a mechanism for the saturation the task describes. If K
applications of a tied block collapse into one, then extra applications are
not adding representational capacity — they are taking a longer route to a
function the layer could already express. Under that account, "more loops"
cannot be the axis that scales, and the observed ceiling at K≈2–4 in our runs
(and at 2–4 in Ouro and "Loop the Loopies", and ~10 in Huginn) is the expected
behaviour rather than an artifact to be engineered away.

### The honest counterweight

The compression is not a useful *recipe*. Against a budget-matched control —
plain K=1 training on the same 60M total tokens, no teacher — the compressed
student **loses by 0.1315 nats** (4.4643 vs 4.3328) at 1.20x the FLOPs. The
teacher is frozen at 4.5551 while the student sails past it, so the KL term
ends up dragging the student back toward a worse function.

So: **compression works as a demonstration and fails as a method.** The
expressivity claim survives the control; the practical claim does not, and is
not made.

### What would make this solid — the controls that have not run

The compression run received the teacher's signal *and* 30M tokens of fresh
labelled data. That confound is the single largest weakness in this report.

| control | config | what it isolates |
|---|---|---|
| **pure distillation, no labels** | `stack_compress_k1_pure` (`ce_weight = 0`) | whether depth-1 reaches depth-4 from the **teacher alone**. This is the clean expressivity test and the run that matters most. |
| teacher continued to 60M | `stack_k4_60m` | whether the student really passed its teacher, or merely passed a teacher that was stopped early |
| K=2 at 60M | `stack_k2_60m` | the missing depth row at the larger budget |
| compression from a deeper teacher | K=8 teacher | whether compressibility has a depth ceiling |
| tied vs untied at matched FLOPs | `stack_small_untied4` | whether any of this is recurrence rather than plain depth |

All are configured and none are run. Until the first of them exists, the
correct statement is **"depth-4's function is reachable at depth 1 given a
target and data"**, not "the teacher transferred it".

## 4. What we claim, and what we do not

**Claimed, with evidence:**

- Looping one layer buys ~0.02 nats at matched parameters and matched tokens
  (E9, ordering stable across 10 consecutive evaluations and confirmed on two
  independent validation subsets).
- The benefit saturates by K≈2: K=4 buys −0.0009 nats over K=2 for 1.24x the
  compute.
- Looping *hurts* early training, monotonically in K, and the mechanism is
  measured: an untrained looped block compounds a near-random map
  (`std_ratio` at step 21 is 0.189 / 0.123 / 0.073 / 0.037 for K=1/2/4/8).
- The extra applications never become redundant; `gap_1_K` grows 4.2–4.7x
  over training. The loops are doing real, non-compressible-by-default work
  (the k=0 control rules out the trivial identity-loop explanation:
  CE(k=0) − CE(k=1) = 1.019 nats at K=4).
- No local dissimilarity objective can force loop progress (E1–E8, three
  independent formulations, three distinct degenerate optima).
- The depth-K computation **is** expressible at depth 1: given an explicit
  target, one application reproduces what four were doing and passes the
  teacher (E10). Recurrence here buys optimisation, not expressivity.
- Distilling a frozen teacher into a shallower student is **worse than just
  training the shallow model**: −0.1315 nats against a budget-matched control.
- Token budget dominates loop count by ~10x at this scale.

**Not claimed:**

- That looping is a good use of compute. It is not: per FLOP the unlooped
  baseline wins at every threshold measured.
- That looping accelerates training. It does the opposite.
- That any of this holds at 100M tokens, or at larger model scale. §6.
- That the gain comes from *recurrence* rather than from *depth*. The
  FLOP-matched tied-vs-untied control (`stack_small_untied4`) has not run.
- That E9's `gap_1_K` growth meant the deep computation was becoming
  inexpressible at depth 1. **E10 refuted that reading of our own earlier
  result**: the gap grew because nothing was asking depth-1 to be good.

---

## 5. Why this design, and what it was built to make measurable

The architecture is deliberately plain — a Qwen3 stack with one tied block in
the middle. It is not claimed to be novel. What it was designed for is to make
the loop question *answerable*, and that is the part worth defending on the
execution criterion:

- **K is the only difference between runs.** Same parameters, bit-identical
  initial weights, same data order, same seed. Residual-init scaling counts
  parameter blocks rather than loop applications precisely so that changing K
  does not change the starting point. Verified by a smoke test.
- **k = 0 is a real forward pass**, bypassing the looped block entirely.
  Without it, "the loops stopped mattering" cannot be distinguished from "the
  loop learned the identity" — and the identity is the *exact global minimum*
  of the distillation objective in E10, so this control is what makes that
  experiment interpretable at all.
- **Four cost axes are always reported** (token, step, FLOP, wall-clock),
  because a looped run buys its extra applications somewhere and no single
  axis is honest on its own.
- **Inherited budgets are charged.** A model distilled from a pretrained
  teacher carries that teacher's tokens and FLOPs, so a compression run cannot
  appear free.
- **A frozen teacher, not a live one.** With shared weights and a stop-grad,
  the distillation objective can be satisfied by degrading the deep branch
  instead of improving the shallow one. Freezing removes that escape route;
  without it E10's result would have been an artifact.

Several of the project's conclusions turned on exactly these controls: the
k=0 row, the frozen teacher, and the budget-matched `stack_k1_60m` each
changed a reading that would otherwise have been wrong — including one of our
own earlier ones (§3b).

## 6. Does this work at larger scale?

The task requires this argument and names a *bad* example — a large learnable
value-embedding matrix, whose benefit dies as parameters and budget grow.
Anything whose usefulness shrinks with scale must be rejected or justified.
Applied honestly, the answer has two halves.

### The components: nothing here is scale-fragile

RMSNorm, RoPE, SwiGLU, GQA, QK-norm, the pre-norm residual layout and
weight-tying of the looped block are all scale-proven or scale-neutral. The
**16k vocabulary and tied input/output embeddings are budget devices, not
contributions** — at 10M parameters the embedding is 63% of the model, so
tying is decisive; at 1B it is marginal. They are forced by the parameter cap
and no claim rests on them. By the value-embedding test they would be rejected
as *contributions*; they are declared as constraints instead.

### The finding: it should generalise, and it predicts looping gets *less* useful with scale

The compression result says the K-step tied computation is inside the
expressive reach of one application of the same layer. The capacity of that
single application grows with width — quadratically in `d_model` for the
attention and MLP projections — while the function being compressed is
produced by the *same* layer. **Whatever a K-step recurrence of a layer can
compute, a wider version of that layer can be trained to approximate in fewer
steps.** So compressibility should hold at least as well at larger scale, not
worse.

That is a scale argument *for the finding* and simultaneously *against the
method the task set out to build*. If looped depth is compressible, then
adding loops is not the axis that buys capacity, and the ceiling observed
across the literature (K≈4 in Ouro, 2 in "Loop the Loopies", ~10 in Huginn)
and in our own runs (K≈2) is structural rather than an engineering failure.

### The cost side moves the wrong way too

At 10M parameters the tied head costs 12.6 MFLOPs/token against 8.5 for one
layer application, so the head subsidises the loops: K=4 costs only **1.40x**
K=1 instead of the 2.0x it would cost if every application were paid for. That
subsidy is an artifact of being tiny. Scaling our shape up with realistic
vocabularies:

| d_model | vocab | params | head share of fwd | K=4 / K=1 |
|---|---|---|---|---|
| 384 | 16k | 9.8M | 60.5% | **1.40x** |
| 768 | 32k | 43M | 55.4% | 1.45x |
| 1536 | 50k | 152M | 50.2% | 1.50x |
| 2048 | 50k | 236M | 43.1% | **1.57x** |
| — | head-free limit | — | 0% | 2.00x |

Looping gets **more** expensive relative to the baseline as models grow, while
the measured benefit is already ~0 past K=2.

### Conclusion, stated plainly

**We do not argue that "more loops" scales, and our own evidence is against
it.** What we argue is that the *reason* it does not scale is now identified
and testable: looped depth is compressible, so extra applications do not add
expressivity. That claim is the one we expect to hold — and to hold more
strongly — at larger scale, and §3b lists the experiments that would confirm
or break it. The single sweep that would settle the practical question is
best-k versus model size (10M / 40M / 150M parameters): if the compressible
depth ceiling rises with width, looping has a future; if it stays at 2, it
does not.

## 7. Reproduction

```bash
pip install -r requirements.txt
python3 tests/smoke.py && python3 tests/smoke_stack.py   # CPU, no data needed

# the compression finding (E10) and its controls
python3 run_all.py --experiments stack_k4,stack_compress_k1,stack_compress_k1_pure,stack_k1_60m
python3 compare.py --plot

# publish the winner (--dry-run stages it without uploading)
python3 upload_hf.py --ckpt out/<best>/best.pt --repo-id <user>/simloop
```

Or open `notebooks/run_kaggle.ipynb` on Kaggle (GPU + Internet on) and Run All.
`run_all.py` runs the smoke tests first and refuses to spend GPU time if they
fail.

---

## 8. Limitations

- **The 100M-token allowance was not fully spent.** The largest runs are 60M
  tokens. Every model here would improve with the remaining budget, and the
  ranking between depths could shift; we report what was measured.
- **No FLOP-matched tied-vs-untied control has run**, so "recurrence" vs
  "depth" is unresolved.
- **K=8 shares `lr=1e-3` and a K-independent init with every other run.** The
  transient table shows that setting is progressively harsher at larger K, so
  any K=8 result is a lower bound, not a verdict on K=8.
- **E1–E8 produced no reference perplexity** — the tied head was untrained in
  those runs, so their val CE (~9.83) sits *above* uniform and bounds nothing.
- **E3** (SimSiam MLP predictor) never ran; predictor asymmetry remains the
  one externally-supported hypothesis we did not test.
- Single seed per configuration. The 0.022-nat effect is stable across
  evaluations and validation subsets, but no seed variance was measured.

## 9. What further testing is needed

Ranked by how much each would change the report's conclusions.

| # | run | cost | what it settles |
|---|---|---|---|
| 1 | `stack_compress_k1_pure` (`ce_weight = 0`) | ~15 min | **The headline claim.** With no labels at all, does depth-1 still reach depth-4's CE? If yes, the compression is the teacher's doing and the confound with extra data is gone. If no, the claim weakens to "depth-1 can be trained to this level given data", which is much less interesting. |
| 2 | `stack_k4_60m` | ~20 min | Whether the student passed a *fully trained* teacher or one stopped early. Also supplies the missing K=4-vs-K=1 point at 60M. |
| 3 | `stack_k2_60m` | ~18 min | Completes the depth row at 60M; tells us whether K=2's advantage over K=1 survives at twice the data. |
| 4 | compression from a K=8 teacher | ~30 min | Whether compressibility has a depth ceiling. If K=8 does **not** compress into 1, there is a real depth threshold and the finding becomes far more interesting. |
| 5 | `stack_small_untied4` | ~40 min | Recurrence vs plain depth, at matched FLOPs. The first question any reviewer asks. |
| 6 | best-k vs model size (10M / 40M / 150M) | hours | Whether the compressible-depth ceiling rises with width — the one experiment that decides if looping has a future at all. |

Runs 1–3 are configured in `configs/` and are the minimum for the compression
claim to stand on its own. Runs 4–6 are the natural continuation and are
beyond the budget of this submission.

---

# Part II — Experiment log

Every experiment run in this project, in order, including the failed ones.
Part I above is the submission summary; this part is the evidence.

Running record of every experiment, including failed ones, per the task
requirements. Constraints and design rationale: `CLAUDE.md`.

---

## E1: `phase1_ssl` — pure loop-consistency pretraining

**Result: total representational collapse within ~20 steps; fixed point by
~step 700. Negative result, terminated at step ~900 (~14.8M tokens).**

### Setup

- Model: 9.44M params (vocab 16k tied, d=384, 2-layer looped block, GQA 6/2,
  QK-norm), config `configs/phase1_ssl.json`, seed 1337.
- Loss: symmetric SimSiam consistency ONLY (`ce_weight=0`, fallbacks 0).
  Two dropout branches (p=0.1), one matched depth n+1 per step sampled from
  [2, 16] weighted toward later depths, per-token negative cosine on
  post-RMSNorm states, stop-grad on target side.
- Data: FineWeb sample-10BT, custom 16k BPE, val = first 2000 docs.
- Hardware: Kaggle GPU, ~7.0 s/step at batch 32x512 (~2.3k tok/s).

### Timeline (from `log.jsonl`)

| step | tokens | lr | consist | std_ratio | step_cos | rel_step |
|---|---|---|---|---|---|---|
| 1   | 16k   | 3e-6   | -0.894  | **0.941** | 0.9990 | 0.044 |
| 21  | 344k  | 7e-5   | -0.991  | **0.194** | 0.9998 | 0.020 |
| 61  | 1.0M  | 2e-4   | -0.997  | 0.054 | 0.9999 | 0.014 |
| 201 | 3.3M  | 6.7e-4 | -0.9989 | 0.032 | 0.99994 | 0.011 |
| 421 | 6.9M  | 1e-3   | -0.99994| 0.006 | 0.99999 | 0.0037 |
| 801 | 13.1M | 9.8e-4 | **-1.0**| 0.0003| **1.0** | 7e-5 |

Val at step 500: `val_consistency` -0.99999, `val_ce` 9.61 ~= ln(16384)=9.70
(head at chance, expected: no CE gradient).

### Findings

1. **Batch collapse came first and almost instantly.** `std_ratio` (per-dim
   std of L2-normalized states; ~1.0 healthy) fell 0.94 -> 0.19 by step 21,
   while lr was still ~7e-5. Cross-branch agreement was "solved" by mapping
   every token state to one direction. No content anchor + no predictor
   asymmetry (the extra-loop predictor is literally f, so g=f) — this is
   SimSiam's own no-predictor ablation, which collapses, reproduced in a LM.
2. **Fixed point followed.** By step ~800: `step_cos`=1.0, `rel_step`~1e-4,
   `consist` exactly -1.0. The loop became idempotent — the saturation
   failure this project is meant to defeat, reached in 13M tokens. The
   attractor is stable (zero gradient at consist=-1), so the run is
   unrecoverable and was stopped.
3. **Diagnostic caveat: erank lies after collapse.** erank stayed at
   100-200 throughout. It is computed on *centered* states; post-collapse
   the mean removes the single shared direction and erank measures the tiny
   residual noise, which is near-isotropic (= high rank). `std_ratio` is
   the primary collapse signal; erank is only meaningful when std_ratio is
   healthy.
4. `state_norm` drifted 19.6 -> 27 (post-norm states, natural scale
   sqrt(384)=19.6): the norm_out gain grew as the loss found the collapse
   direction. Mild, but worth watching in later runs.

### Decision

Per the pre-agreed plan: enable the fallback terms ->
`configs/phase1b_vicreg.json`: `var_weight=25`, `cov_weight=1` (VICReg
ratios) against batch collapse; `progress_weight=1`, `margin=0.05` (natural
healthy step size was 0.02-0.08 in sqrt(d) units) against the fixed point;
`progress_alpha=1.0` (constant — a decayed schedule licenses late-loop
saturation; see CLAUDE.md). Best-checkpoint metric switched to `val_obj`
(weighted consist+var+cov on val): with the fallback on, raw
`val_consistency` would select the *most collapsed* checkpoint.

### Preregistered prediction for E2 (`phase1b_vicreg`)

Var/cov should prevent batch collapse and the progress hinge should prevent
the fixed point. But the combined objective still admits solutions that
compute nothing useful: e.g. a fixed rotation applied per loop is perfectly
cross-branch consistent, variance-preserving, and moves every step. If E2
"succeeds" on its own metrics, the test of whether the representations
carry linguistic content is CE probing / phase 2 — not the SSL losses.
Written down before running, so the outcome can be scored against it.

### Addendum: accidental E1 replay (determinism check)

A second launch mistakenly reused `configs/phase1_ssl.json` and reproduced
E1's trajectory bit-for-bit (step 1: consist -0.8936665058135986,
std_ratio 0.9409852623939514 — identical to 16 digits). No new information
about the method, but it verifies end-to-end determinism of the pipeline
under the fixed seed. Terminated early.

Decision update: alongside E2 (fallback terms), add **E3
(`phase1c_mlp_predictor`)** — a SimSiam-style bottleneck MLP predictor
(384->96->384, +74k params, total 9.51M; train-only, constant lr, no weight
decay), with all fallback terms at 0. Rationale: the extra-loop predictor
has g=f, which is SimSiam's no-predictor ablation (known to collapse); E3
tests whether predictor asymmetry ALONE fixes collapse, cleanly separated
from E2's explicit variance/progress pressure. Since E1 collapsed by step
21, both run first as ~10M-token probes (`--max-tokens 10000000`); the full
100M budget goes to whichever holds std_ratio up.

---

## E2: `phase1b_vicreg` — consistency + VICReg + progress hinge

**Result: collapse solved, but the representations carry no measurable
linguistic content. The preregistered "empty solution" prediction was
confirmed.** 10M-token probe, 611 steps, ~73 min on Kaggle T4.

### Change from E1

Model byte-identical. Loss only: `var_weight` 0 -> 25, `cov_weight` 0 -> 1,
`progress_weight` 0 -> 1, `progress_margin` 0.5 -> 0.05,
`best_metric` val_consistency -> val_obj.

### Training dynamics (contrast with E1 at matched steps)

| step | E1 std_ratio | **E2 std_ratio** | E1 rel_step | **E2 rel_step** | E2 consist |
|---|---|---|---|---|---|
| 1   | 0.941 | 0.941 | 0.044  | 0.044 | -0.894 |
| 21  | 0.194 | **0.768** | 0.020  | 0.043 | -0.906 |
| 61  | 0.054 | **0.857** | 0.014  | 0.062 | -0.841 |
| 301 | ~0.023| **0.997** | ~0.010 | 0.067 | -0.550 |
| 601 | ~0.001| **0.997** | ~1e-4  | 0.049 | -0.848 |

Collapse never occurred. `erank` reached ~360/384; `var` fell to ~1e-5 and
`cov` to ~0.05 (both terms satisfied); the progress hinge was inactive
(~0) at most steps, i.e. the loop moved more than the 0.05 margin on its
own. `state_norm` stayed at 19.6-20.8 (natural scale sqrt(384)=19.6) — no
norm drift, unlike E1's 19.6->27.

### Evaluation (best.pt, k=1..24, val 1,539,584 tokens)

| k | ce | ppl | bpb | cumulative gain |
|---|---|---|---|---|
| 1  | 9.8639 | 19223.9 | 3.4491 | — |
| 3  | 9.8447 | 18857.6 | 3.4424 | 52% |
| 8  | 9.8332 | 18643.2 | 3.4384 | 83% |
| 16 | 9.8281 | 18547.3 | 3.4366 | 97% |
| 24 | 9.8271 | 18530.0 | 3.4363 | 100% |

### Findings

1. **The anti-collapse terms work.** Both E1 failure modes are gone. As an
   intervention on the stated problem this is a clean success.
2. **CE is worse than uniform.** ln(16384)=9.7041; the model sits at 9.827.
   Expected with `ce_weight=0` (the tied head is untrained, so its logits
   are arbitrary, and arbitrary loses to uniform in expectation). The
   consequence matters: **ppl/bpb here cannot measure representation
   quality**, so E2 is neither confirmed nor refuted by these numbers.
3. **Total k=1->24 gain is 0.037 nats, and it saturates.** 52% by k=3, 83%
   by k=8, 97% by k=16 — the Huginn-shaped curve the project exists to
   defeat, reproduced under the SSL objective. Later loops still move
   (rel_step 0.022 at k=24) but buy almost nothing.
4. **No abstraction hierarchy.** Probe gap (within- minus across-category
   cosine) peaks at 0.0056 at k=7 and decays to 0.0004 by k=24 — against
   the hypothesis that depth merges chair/table into furniture. NOT a
   refutation of the idea: a model never trained to predict anything has no
   reason to build semantic categories. The hypothesis is untestable until
   CE is on.
5. **Preregistered prediction confirmed.** E1's report entry predicted that
   E2 could satisfy consistency + variance + progress simultaneously while
   computing nothing useful (e.g. a per-loop fixed rotation). All four
   metrics are satisfied; the k-sweep and probe show no content. This is
   what that solution looks like.

### Which term actually prevented collapse

Weighted contributions from the log (consist x1, var x25, cov x1, prog x1):

| step | consist | 25*var | cov | prog | dominant |
|---|---|---|---|---|---|
| 1   | -0.894 | 2.603 | 22.554 | 0.0065 | cov (87%) |
| 21  | -0.906 | 5.879 | 6.827  | 0.0071 | cov (50%) |
| 101 | -0.494 | 0.535 | 1.040  | 2e-5   | cov (50%) |
| 221 | -0.325 | 0.007 | 0.082  | 2e-6   | consist (79%) |
| 601 | -0.849 | 0.000 | 0.050  | 0.0024 | consist (94%) |

1. **Covariance + variance did the work.** At step 21 — the step where E1
   was already at std_ratio 0.19 — var+cov contributed 12.7 against
   consistency's 0.91, a 14x gradient advantage. Collapse became the
   expensive option.
2. **Consistency was traded away, then re-earned.** It degraded -0.894 ->
   -0.325 (step 221) while the model escaped the collapsed region, then
   recovered to -0.849 once var/cov were satisfied. The end state is
   consistency re-optimized inside a region the regularizers fenced off,
   not consistency plus regularizers.
3. **The progress hinge was a no-op.** Its weighted contribution never
   exceeded 0.0024 against a total loss magnitude of ~0.8 (<0.3%). It never
   had to fire, so it is UNVALIDATED — we have no evidence it defeats
   saturation.
4. **As designed, it probably cannot.** It measures displacement
   `||z_{n+1} - z_n||`, not information gain. A pure rotation satisfies any
   margin while adding nothing, and the k-sweep shows exactly that: at k=24
   rel_step is still 0.022 (moving) while the k=16->24 CE gain is 0.001
   nats (contributing nothing). Motion without progress; the guard passes
   while the failure it targets occurs anyway.

**Design correction:** an anti-idempotence term must be defined on
information gain, not displacement — e.g. requiring CE at depth n+1 to
improve on CE at depth n. That is only definable once the CE anchor is on,
which is a second, independent reason the next run must be the baseline.

### Decision

The missing piece is not another SSL variant — it is a **baseline**. There
is still no CE-trained model in this repo, so there is no reference ppl,
and no evidence about whether loop saturation even occurs at this scale.
Next: `configs/base_ce.json` (consist 0, ce 1, anytime-CE at the sampled
depth, everything else identical) to establish the ppl-vs-K curve that
every later claim must be measured against.

---

## E4: `phase1d_loopce` — consistency + maximized loop cross-entropy

**Result: collapsed, and the anti-idempotence term CAUSED the collapse
rather than merely failing to prevent it.** Both preregistered predictions
resolved; run stopped at step 401 (~6.6M tokens). Replaces E2's three
fallback terms with a single anti-idempotence term of the user's design.

### Loss

`L = consist - loop_ce_weight * alpha**n * CE(softmax(z_n/tau), softmax(z_{n+1}/tau))`

with `var = cov = progress = 0`, `ce = 0`. CE is taken over the FEATURE
dimension (d=384) of post-RMSNorm states and **maximized**: consecutive loop
states must stay distinct. Weight 0.1, tau 1.0, alpha 1.0 (constant),
mode "ce". (E1/E2 term code is retained, weighted 0, so both remain
reproducible.)

### Why this is a better anti-idempotence term than E2's progress hinge

The progress hinge measured displacement `||z_{n+1}-z_n||`, which a pure
rotation satisfies for free — E2's k-sweep showed exactly that (rel_step
0.022 at k=24 while the k=16->24 CE gain was 0.001 nats). A distributional
divergence cannot be satisfied by an isometry in the same trivial way:
rotating the state changes which coordinates carry mass, so softmax(z_n)
and softmax(z_{n+1}) genuinely differ.

### Measured scale at init (d=384, log d = 5.9506)

| k | CE | H(p_n) | KL | cos(z_n, z_n+1) |
|---|---|---|---|---|
| 1 | 6.2845 | 5.4551 | 0.8294 | 0.171 |
| 2 | 5.7908 | 5.4428 | 0.3479 | 0.652 |
| 4 | 5.4862 | 5.4476 | 0.0387 | 0.963 |
| 6 | 5.4593 | 5.4475 | 0.0119 | 0.989 |

**CE = H(p_n) + KL(p_n||p_{n+1}), and H dominates** (5.45 of 5.5). So ~98%
of the term is the entropy of the current state — pushing each token's
features toward uniform across dimensions — and only 2-15% is the
depth-divergence actually intended. H and KL are logged separately;
`loop_ce_mode: "kl"` isolates the divergence if H proves to be doing the
work. Weight 0.1 makes the term's magnitude (~0.55) comparable to
consistency (~0.9) at init.

### Preregistered predictions

1. **Batch collapse is unguarded and may recur.** E1's failure was all
   tokens mapping to one direction; only cross-TOKEN terms (var/cov, a
   predictor, or CE) prevent it. loop_ce is per-token across depth: a
   collapsed state that merely rotates between depths satisfies consistency
   AND loop_ce simultaneously. E2's own analysis showed var+cov, not the
   depth term, were what stopped E1. So the base rate favors collapse; the
   training banner now prints `batch-collapse=NO` for this config.
2. **If it does NOT collapse**, the entropy component of CE is the likely
   reason — maximizing H(p_n) spreads each state's mass across dimensions,
   which is a per-token echo of the variance term. That would be a genuinely
   interesting finding and is distinguishable in the logs: watch whether
   `loop_ce_h` rises while `std_ratio` holds.
3. **Idempotence should be defeated** regardless of 1-2: `loop_ce_kl` going
   to ~0 is the signature of a fixed point, and the term directly opposes it.

### Outcome

| step | loop_ce | H | KL | std_ratio | erank | step_cos |
|---|---|---|---|---|---|---|
| 1   | 5.446 | 5.445 | 1.1e-3 | 0.941 | 24.4 | 0.9990 |
| 21  | 5.647 | 5.647 | 2.1e-4 | 0.205 | 28.5 | 0.9998 |
| 61  | 5.849 | 5.848 | 4.9e-5 | 0.052 | 154.8 | 0.99990 |
| 201 | 5.935 | 5.935 | 4.8e-6 | 0.015 | 18.5 | 0.99996 |
| 401 | 5.945 | 5.945 | 6.7e-6 | 0.0099 | 8.8 | 0.99992 |

1. **Prediction 1 confirmed: batch collapse recurred**, on a trajectory
   nearly identical to E1 (std_ratio at step 21: E1 0.194, E4 0.205; at
   step 61: E1 0.054, E4 0.052). loop_ce provided no cross-token pressure,
   as the banner warned.
2. **Prediction 2 refuted, in the worst direction.** The entropy component
   did not act as a variance surrogate. It did the opposite:
   **H(p) is maximal exactly when softmax(z) is uniform, i.e. when z is a
   CONSTANT vector.** RMSNorm maps a constant vector to a constant vector,
   so this is reachable and stable, and it is simultaneously total batch
   collapse (all tokens identical) and total idempotence (all depths
   identical). Verified numerically: H(constant)=5.9506=ln 384,
   H(random N(0,1))=5.4676. E4 reached **5.945 = 99.91% of the
   constant-vector maximum**.
3. **Prediction 3 refuted.** Idempotence was not defeated; it was completed.
   KL fell 1.1e-3 -> 6.7e-6 (160x) while the term reporting on it rose to
   99.9% of ceiling. **The anti-idempotence metric was gamed by the thing
   it was meant to prevent.**
4. `state_norm` drifted 19.6 -> 22.7 as the RMSNorm gain grew under the
   maximization — a second reason to saturate the term.

### Lesson

Maximizing CE = H(p_n) + KL(p_n||p_{n+1}) offers the optimizer two routes,
and the cheap one (raise H) leads to the degenerate constant vector. Only
the KL term measures what was intended. **`mode="kl"` is mandatory**; the
`"ce"` formulation is not a weaker version of the idea but an
anti-objective. This generalizes E2's lesson: an anti-idempotence term must
be constructed so that no degenerate state maximizes it — displacement
fails to rotations (E2), CE fails to constant vectors (E4).

---

## E5: `phase1e_sched` — depth-scheduled repulsion vs consistency

**Status: configured, not yet run.**

### Loss

```
L(n) = w_cons(n) * consist  -  w_rep(n) * loop_ce_weight * CE(z_n, z_{n+1})
w_rep(n)  = n**-p          w_cons(n) = 1 - n**-p          (p = 1.0)
```

`loop_ce_weight` 0.15, `mode="logkl"`, `cap=0.0`; var/cov/progress/ce all 0.
(Originally configured with `mode="ce"` at weight 0.2; changed after E4
showed that formulation drives a constant-vector collapse — it would have
applied maximum pressure at exactly the shallow loops meant to preserve
detail. The cap saturates the maximization so it cannot inflate state
norms, as E4's 19.6 -> 22.7 norm drift did.)

**Why `logkl` and not `kl`.** KL spans ~1e-6..1 in practice, so a linear
weight is either negligible or explosive. At the KL actually observed
(~1e-3) a weight of 1.0 contributes 0.0002 against consistency's 0.90 — a
4000x mismatch, i.e. the repulsion term was effectively absent. `log KL`
fixes the conditioning: its gradient d/dKL = 1/KL grows exactly as the loop
approaches idempotence and saturates once states are already separated, so
one weight works across the whole range.

| KL | contribution, `kl` @1.0 | contribution, `logkl` @0.15 |
|---|---|---|
| 1e-5 | 0.00001 | 1.720 |
| 1e-3 | 0.00017 | 1.021 |
| 1e-2 | 0.00219 | 0.634 |
| 0.38 | 0.0567 | 0.146 |
| 3.7  | 0.5606 | -0.198 |

Against a consistency term of ~0.90, `logkl` is the only variant where the
repulsion is actually the dominant force near idempotence. Shallow loops are trained
almost purely to keep consecutive states DISTINCT (preserve detail);
deep loops almost purely to make the two dropout branches AGREE (abstract).

| n | w_rep | w_cons | 1 | 2 | 4 | 8 | 16 | 64 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| w_rep  | | | 1.000 | 0.500 | 0.250 | 0.125 | 0.0625 | 0.0156 | 0.0010 |
| w_cons | | | 0.000 | 0.500 | 0.750 | 0.875 | 0.9375 | 0.9844 | 0.9990 |

### Why a power law rather than an exponential

The requirement was a nonlinear schedule that remains meaningful for an
unbounded number of loops. A power law is the only form that is genuinely
scale-free: `w(2n)/w(n) = 2**-p` is independent of n, so the schedule has
no characteristic depth. An exponential `a**n` has a characteristic scale
~`1/ln(1/a)` and zeroes the repulsion after a fixed handful of loops no
matter how many are run — it cannot "scale to infinite steps" in the
intended sense. Verified in tests: the halving ratio is constant to 1e-12
across n = 1, 4, 16, 64, 256.

### Design intent (user's)

Depth is a coarsening process: early loops keep detail, later loops merge
detail into abstraction, and at sufficient depth representations collapse
by design. Prediction then reads out at whatever depth carries the right
granularity, via early exit. Collapse at depth is not a failure mode here
but the intended terminal state.

### Outcome (run at commit cb5b2ce, i.e. with the pre-fix `mode="ce"`)

Collapsed. std_ratio 0.941 -> 0.239 (step 21) -> 0.056 (61) -> 0.050 (81),
with loop_ce_h climbing 5.445 -> 5.838 toward ln 384. The schedule bought
essentially nothing.

**Three-point control on the depth axis.** E1, E4 and E5 differ only in the
anti-idempotence treatment — none, flat CE repulsion at 0.2 weight-units,
and scheduled CE repulsion at double that — and all three collapse on the
same curve:

| step | E1 (none) | E4 (ce@0.1 flat) | E5 (ce@0.2 sched) | E2 (var/cov) |
|---|---|---|---|---|
| 1  | 0.9410 | 0.9410 | 0.9410 | 0.9410 |
| 21 | 0.1942 | 0.2050 | 0.2385 | **0.7684** |
| 41 | 0.1475 | 0.1487 | 0.1671 | **0.8080** |
| 61 | 0.0541 | 0.0523 | 0.0558 | **0.8572** |
| 81 | 0.0481 | 0.0460 | 0.0498 | **0.9394** |

**The collapse trajectory is invariant to every depth-axis intervention
tried, to within 0.005 at step 81.** The only run that departs from it is
the only one with a cross-TOKEN term. This is the strongest empirical
result in the project so far, and it is a clean separation of concerns:

- Batch collapse (all tokens -> one direction) is a **cross-token** failure
  and only cross-token terms (var/cov, a predictor, or CE) address it.
- Idempotence (all depths -> one state) is a **cross-depth** failure and
  loop_ce/progress address it.

Reweighting along the depth axis cannot fix a cross-token failure, no
matter how the schedule is shaped. Every experiment that omits a
cross-token guard reproduces the same curve at ~40 GPU-minutes each.

### Preregistered predictions

0. **Shallow depths are now the only guarded region, and only weakly.**
   E4 showed loop_ce provides no cross-token pressure in any mode, so
   nothing here guards batch collapse at any depth. The schedule merely
   changes *where* the unguarded consistency term dominates.
1. **Deep collapse is guaranteed, not risked.** As n grows the objective
   converges to pure consistency, which is exactly E1 — and E1 collapsed in
   ~20 steps with nothing opposing it. The eval k-sweep already reports
   std_ratio per k, so the *collapse depth* is directly measurable: expect
   std_ratio to hold at small k and fall beyond some k*.
2. **The k* that matters.** The design succeeds if val CE has its minimum at
   some intermediate k* with std_ratio still healthy there, i.e. useful
   compute happens before the collapse front. It fails if CE is minimized at
   k=1-2, which would mean the loop never earns its depth.
3. **Tension with the task's headline ask.** The task requests lowest val
   ppl *via a large number of loops*. If k* is small (3-8), this design
   wins on representation quality per loop but saturates early on the stated
   metric. Which claim is being optimized should be settled before the full
   100M-token run.

---

## E6: `phase1f_guarded` — the scheduled design, with the guard that works

**Status: configured, not yet run.** First configuration that tests the
depth-schedule idea in a regime where collapse is not swamping the result.

E5's loss plus `var_weight=25`, `cov_weight=1`. Everything else identical:
power-law schedule p=1.0, `loop_ce_mode="logkl"` at 0.15, ce=0,
progress=0. Banner reads `batch-collapse=yes | depth/idempotence=yes` —
the first phase-1 config for which both are true.

**Rationale.** E1/E4/E5 established that depth-axis terms do not affect
batch collapse; E2 established that var/cov do, and are the only thing
tried that does. The user's schedule and the logkl repulsion are claims
about how depth should be *used*, which cannot be evaluated while the
representation is collapsing for an unrelated reason. This config holds the
cross-token failure fixed so the cross-depth question becomes measurable.

**What it tests.** With std_ratio held up by var/cov, does the schedule
produce the intended structure — detail preserved at shallow k, abstraction
at deep k? The measurements that answer it already exist: `loop_ce_kl` per
step (idempotence defeated or not), std_ratio per k in the eval sweep
(where the collapse front sits), and the probe's within/across category gap
per k (whether the coarsening is semantic).

---

## E7: `phase2_allsteps` — full-trajectory gradients, crossover-controlled schedule

**Status: configured, not yet run.** Supersedes E6. Two changes from E5/E6,
both requested by the user.

### 1. Loss at every step, not one sampled step

Previously one pair depth n was sampled per optimizer step and only that
pair produced gradient — 1 of 14 available terms per batch. Now both dropout
branches run once for K=15 steps and **every** pair (n, n+1) for
n in [1, 14] contributes; the 14 per-step losses are averaged and a single
backward is taken. Averaging the losses and differentiating once is exactly
the mean of the per-step gradients (differentiation is linear), at a
fraction of the cost of 14 separate backward passes.

Verified: restricting the all-steps path to a single n reproduces the
single-step path's loss exactly (22.758501 == 22.758501, dropout off).

Cost: one forward per branch either way, but the backward now spans the
whole trajectory. Activation memory at B=16, T=512, K=15 is ~384 MiB of
states in bf16 plus checkpoint buffers, so `batch_size` moves 32 -> 16 with
`grad_accum` 1 -> 2: **16,384 tokens/step, unchanged from every earlier
run**, so token accounting stays comparable.

### 2. Hill schedule with an explicit crossover

The power law `n**-p` crosses 0.5 at n=2 regardless of p, so it could not
express "CE dominates for the first 5 steps". Replaced by

```
w_rep(n) = 1 / (1 + (n/n0)**p)        n0 = 6.0,  p = 2.0
```

which puts the crossover exactly at n0 and lets p control the decay
independently.

| n | 1 | 2 | 3 | 4 | 5 | **6** | 7 | 8 | 14 | 128 |
|---|---|---|---|---|---|---|---|---|---|---|
| w_rep | .973 | .900 | .800 | .692 | .590 | **.500** | .424 | .360 | .155 | .002 |

CE dominates for n = 1..5 and consistency from n = 6 on, as specified. The
tail is still power-law: w(2n)/w(n) -> 2**-p = 0.25 (measured 0.25164 at
n=64, 0.25001 at n=1024), so the schedule remains scale-free for large n
and does not acquire a characteristic depth.

### Also new: per-step profile logging

Each logged step now carries a `profile` object with per-n arrays of
`w_rep`, `consist_cos`, `loop_ce_kl` and `std_ratio`. The depth structure
the schedule is supposed to create is therefore visible during training,
not only in the post-hoc eval sweep.

### Configuration

Guards read `batch-collapse=yes | depth/idempotence=yes` — var=25, cov=1
retained from E6 on the E1/E4/E5 evidence that nothing else prevents batch
collapse. `ce_weight` still 0.

### Outcome

**The first run where the SSL objective behaves as designed. No collapse,
idempotence genuinely defeated — and still no measurable language content.**
10M-token probe, 611 steps, ~98 min.

| metric | E1 | E2 | E4 | E5 | **E7** |
|---|---|---|---|---|---|
| std_ratio (final) | 0.001 | 0.997 | 0.010 | collapsed | **0.930** |
| erank / 384 | ~150 | ~360 | ~9 | — | **353** |
| branch_cos | 1.000 | 0.849 | 0.9997 | — | **0.646** |
| rel_step | 1e-4 | 0.049 | 0.011 | — | **0.322** |
| step_cos | 1.000 | 0.9988 | 0.9999 | — | **0.941** |
| loop_ce KL | — | — | 6.7e-6 | — | **5.33** |

1. **Idempotence is defeated, decisively.** KL rose 0.045 -> 5.33 (~120x),
   `rel_step` 0.047 -> 0.32, `step_cos` 0.999 -> 0.941. Per-step KL at
   step 601 reaches 11.1 at n=1. Against E4's KL of 6.7e-6 this is a
   different regime entirely, and it validates `logkl`: the 1/KL gradient
   did exactly what it was added for.
2. **A phase transition at step ~320.** `loop_ce_h` fell 5.44 -> 2.33 while
   KL rose 0.1 -> 5.3. H falling means states stopped being near-uniform
   across features, i.e. moved AWAY from the constant vector E4 converged
   to. The two failure modes are visibly anti-correlated here.
3. **The depth structure came out backwards.** The schedule weights
   consistency more with depth, but achieved agreement runs the other way:
   at step 601 `consist_cos` is 0.786 at n=1 and 0.601 at n=14, decreasing
   monotonically. Independent dropout is applied at every loop, so branch
   divergence ACCUMULATES with depth faster than the rising consistency
   weight can pull it back. The schedule's intent (detail shallow,
   agreement deep) is fighting the architecture's noise accumulation.
4. **No depth benefit in CE.** k=1..24 val CE oscillates in 9.84-9.89 with
   no trend (best k=2 at 9.8415, k=24 at 9.8564). Flat, not saturating —
   there is no curve to speak of.
5. **Unigram baseline measured for the first time: ce=7.5476, ppl=1896.10,
   bpb=2.6392.** E7's val CE of 9.861 is 2.31 nats WORSE than context-free
   token frequencies, and worse than uniform (9.7041). As in every phase-1
   run this is dominated by the untrained tied head, so it bounds nothing
   about the representations — which is exactly what motivated `probe_lm.py`.
6. **Abstraction probe:** gap peaks at 0.0067 (k=7) and decays to ~0 by
   k=16, same shape as E2 at slightly larger magnitude. Absolute cosines
   rose to ~0.45-0.50 (E2: ~0.18), so states are globally more similar
   while category structure remains ~1% of that similarity.

### New tool: `probe_lm.py`

Every phase-1 eval conflates "are the representations informative" with
"is the tied head trained". The linear probe separates them: freeze the
model, train one linear readout (d -> vocab, with bias) per depth on frozen
post-RMSNorm states, report val CE per depth.

Because the readout has a bias, a zero-weight probe reproduces the unigram
distribution exactly, so **unigram (7.5476) is the probe's floor** and any
CE below it is genuine context information carried by the loop state. A
randomly-initialised model of identical shape is probed as a control, so a
win must be attributable to training rather than to the probe's own
capacity. Validated on i.i.d. synthetic data containing no context
information: the probe correctly fails to beat unigram there.

Probe heads are diagnostic — discarded, never checkpointed, and outside the
model's parameter budget. `run_all.py` runs the probe automatically after
eval.

---

## E8: `phase2_inputaug` — augmentation at the input, deterministic loop

**Status: configured, not yet run.** Fixes a discrepancy between the
specified architecture and what E1-E7 actually ran.

### The discrepancy

The specified design is "two dropouts of the same input are passed into the
network" — augmentation applied ONCE, at the input. What E1-E7 ran was
`z0 = model.embed(x)` shared by BOTH branches (train.py:140), with the
branches diverging only through ordinary transformer dropout inside the
block (model.py:90,115,116), **resampled at every one of the K loop
applications**. There was no input augmentation at all.

This was an implementation choice, following SimCSE's finding that dropout
beats discrete text augmentation. It is not equivalent to the spec, and the
difference has a measurable consequence.

### Why the spec's version is the better experiment

CLAUDE.md's guiding principle is that the loop should be **contractive in
nuisance directions**. With a perturbation injected once and a deterministic
loop, branch agreement as a function of depth measures exactly that: rising
`consist_cos` with k IS contraction of the nuisance. With fresh noise at
every loop, contraction cannot be measured, because new nuisance arrives
faster than the loop can remove it.

E7 showed this directly: `consist_cos` fell monotonically with depth
(0.786 at n=1 -> 0.601 at n=14) **despite** the schedule weighting
consistency more heavily at depth. That profile is not the schedule failing;
it is noise accumulation outrunning it.

### Change

`SimLoopConfig.aug_mode`:
- `"loop"` (E1-E7 behaviour, preserved): layer dropout p, `in_drop` p=0.
- `"input"` (E8): `in_drop` p=dropout applied to the embedding once per
  branch, layer dropout forced to 0, so the loop is fully deterministic.

Both loss paths and `validate()` now call `model.embed_aug(x)` once per
branch rather than sharing one `z0`. In `"loop"` mode `embed_aug` is exactly
`embed`, so E1-E7 remain bit-for-bit reproducible.

Measured branch separation at z0 with p=0.3: cosine 0.695.

### Outcome

**Two findings: the loop IS contractive in nuisance directions for the first
~2 steps (first direct evidence for the core hypothesis), and the loop has
settled into a PERIOD-3 LIMIT CYCLE that satisfies every anti-idempotence
term while going nowhere.**

#### Contraction (the measurement E8 was built for)

Dropout at p=0.1 gives an expected branch cosine at z0 of (1-p) = 0.900.
The profile at step 601 (entries are depths 2..15):

| depth | 0 (z0) | 2 | 3 | 5 | 8 | 11 | 15 |
|---|---|---|---|---|---|---|---|
| consist_cos | 0.900 | **0.973** | 0.971 | 0.958 | 0.944 | 0.930 | 0.914 |
| divergence (1-cos) | 0.100 | **0.027** | 0.029 | 0.042 | 0.056 | 0.070 | 0.086 |

The first two loops **contract the input perturbation 3.7x** (0.100 ->
0.027). From depth 2 onward it **expands 3.2x** (0.027 -> 0.086). So the
answer to E8's question is neither of the simple options: the loop is
strongly contractive at first and mildly expansive thereafter. Training
moved it toward contraction (at step 81 the depth-2 cosine was only 0.816),
so the property is learnable — it just does not persist with depth.

#### The period-3 limit cycle

KL between consecutive states, step 601, by n:

| n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KL | 15.2 | **3.9** | 12.9 | 13.4 | **3.9** | 12.4 | 12.9 | **3.6** | 11.3 | 11.6 | **3.4** | 9.5 | 9.1 | **3.0** |

Low exactly at n = 2, 5, 8, 11, 14 (n = 2 mod 3). The eval k-sweep carries
the same period: val CE is best at k = 2 mod 3 (9.8156-9.8265) and worst at
k = 1 mod 3 (9.8705-9.8783), and `step_cos` peaks at k = 0 mod 3.

`z_{n+3} ~ z_n`. Consecutive states differ enormously, so `logkl` reports
complete success (KL up to 15.2), while the trajectory returns to itself
every three steps and accumulates nothing.

**This is the third degenerate maximizer found, completing a pattern:**

| term | intended meaning | degenerate maximizer | run |
|---|---|---|---|
| `progress` (displacement) | states must move | a pure rotation | E2 |
| `loop_ce` mode `ce` | states must differ | a constant vector | E4 |
| `loop_ce` mode `logkl` | states must diverge | a period-3 limit cycle | E8 |

**Lesson: no measure of LOCAL dissimilarity between consecutive states can
force GLOBAL progress.** Every such term is satisfied by some orbit that
never converges and never improves. An anti-idempotence objective has to be
anchored to the task — e.g. requiring CE at depth n+1 to beat CE at depth n
— which is only definable once `ce_weight > 0`. Three independent
formulations have now failed in the same way for the same structural reason.

#### Other measurements

- No collapse: std_ratio 0.893, erank 364/384.
- Abstraction probe gap is now NEGATIVE at every k (-0.001 to -0.0067):
  within-category cosine is slightly BELOW across-category. E7's gap was
  weakly positive. Either way it is under 1% of the ~0.5 baseline
  similarity, so there is no category structure in either direction.
- val CE 9.837 at K=15, still above uniform: the tied head remains
  untrained, as in every phase-1 run.

#### New diagnostic: `cycle_spectrum` in `eval.py`

Reports mean `cos(z_k, z_{k+lag})` for lag 1..6 and flags a peak away from
lag 1 as a limit cycle. Validated on synthetic trajectories: a period-3
sequence peaks at lags 3 and 6 (cos 1.000) while monotone drift decays
smoothly (0.382 -> 0.318). Every future eval reports it automatically, so
this failure mode cannot go unnoticed again.

### What E8 tested

`consist_cos` vs depth becomes the headline diagnostic, and its SIGN is the
result:
- **rising with k** -> the loop contracts input nuisance, which is the
  property the whole method is premised on;
- **flat** -> the loop is isometric in the nuisance directions;
- **falling** -> the loop AMPLIFIES input perturbations, which would mean
  depth is actively destroying information and would explain the flat CE
  curve in E7 far better than anything proposed so far.

---

## E9: `stack_k*` — is a looped layer a TRAINING ACCELERATOR?

**Pre-registered before running.** Predictions are written down here first so
the outcome cannot be re-narrated afterwards.

### The idea (user's)

A different reason to loop than E1–E8 pursued. Running the same layer several
times in a row may make it **train faster**: the layer is being asked to
produce, in one application, an output it is not yet good enough to produce,
and repeating the application lets it arrive at that output over several
easier steps while it is still weak. Two follow-ons:

1. **The loops should become redundant.** If the layer eventually learns to do
   in one application what it needed several for, the extra applications stop
   changing the output and can be **dropped**, leaving a shallow, cheap model
   that got there faster.
2. **If they do not, force it.** Train the *first* application to produce the
   output that all K applications produce — deep-to-shallow self-distillation
   — so the layer is taught directly what is wanted of it.

### Relation to E1–E8: the anti-goal is inverted

CLAUDE.md §6 names idempotence (`f∘f = f`) as the failure mode to defeat: it
is what makes extra compute worthless. **E9 wants exactly that outcome**, for
a different purpose — here idempotence means "the scaffolding did its job and
can be removed". The two directions are not in conflict, they answer different
questions (FLOPs-per-parameter scaling vs optimisation speed), but the report
must not quote E9 as progress on the E1–E8 goal. If E9's loops turn out *not*
to become redundant, that is simultaneously a negative result for idea 1 and a
positive one for the original task.

E9 also fixes the largest hole in §8.7: **no CE-anchored model was ever
trained**, so nothing in E1–E8 could be compared to a working language model.
Every E9 run is a plain next-token-prediction model with a real perplexity.

### Architecture (new: `simloop/stack.py`, `StackedLoop`)

```
embed -> [1 unlooped layer] -> ( 1 looped layer ) x K -> [1 unlooped layer] -> RMSNorm -> tied head
```

Qwen3 primitives reused verbatim from `simloop/model.py` (RMSNorm, RoPE,
SwiGLU, GQA, QK-norm). Deliberately a separate class, so every E1–E8 result
stays bit-reproducible.

| | |
|---|---|
| params | **9,962,496** ≤ 10M, tied 16k embedding |
| d_model / d_mlp | 384 / 720 |
| blocks | 1 pre + 1 looped + 1 post (3 parameter blocks) |
| data | unchanged — same tokenizer, same shards, same held-out val split |
| dropout | **0.0** (well under one epoch, and it would confound K) |
| tokens/step | 16,384 (batch 16 x seq 512 x accum 2) — identical in every run |

The micro-batch is 16 rather than 32 because the logits tensor at V=16,384 is
~0.5GB in fp16 plus an fp32 copy inside `cross_entropy`; tokens-per-step is
held at 16,384 by grad accumulation so the curves stay comparable.
Mixed precision picks bf16 where the GPU supports it and fp16 + GradScaler
otherwise (a Kaggle T4 is sm_75 and has no native bf16).

`d_mlp = 720` rather than 1024: 720 is the largest value for which three
parameter blocks plus a tied 16k embedding fit under 10M.

**The controlled comparison.** Initialisation does not depend on K — the
residual-init scale counts *parameter blocks*, not loop applications — so the
K=1, 2, 4 and 8 runs start from bit-identical weights, consume the same data
in the same order under the same seed, and differ **only** in how many times
the middle block is applied. Verified by smoke test [2].

### Cost of a loop application

| K | FLOPs/token (fwd+bwd) | vs K=1 |
|---|---|---|
| 1 | 63.3M | 1.00x |
| 2 | 71.8M | 1.13x |
| 4 | 88.8M | 1.40x |
| 8 | 122.9M | 1.94x |

Extra loops are **cheap** here, because the tied head (2·384·16384 = 12.6
MFLOP/token) is a fixed cost that dwarfs one layer application (8.5
MFLOP/token). This matters for the FLOP-matched comparison required by
CLAUDE.md §5: K=4 has to be only 1.40x better per token to break even per
FLOP, not 4x. It is also a scale caveat — at a larger d_model the head stops
dominating and the ratio moves toward K.

### What is measured

Learning speed is reported four ways, because a looped run buys its extra
applications somewhere and no single axis is honest on its own:

* **per token** — the task's hard constraint is 100M tokens, so this is the headline;
* **per step** — what "optimisation speed" usually means;
* **per FLOP** — the compute-matched comparison;
* **per wall-clock minute** — what it costs on the rented GPU.

`compare.py` reports tokens/steps/PFLOPs/minutes to first reach each of a
ladder of validation-CE thresholds, with the ratio against the K=1 run.

**Every eval records val CE at every k in [0, 8]**, including **k = 0, which
bypasses the looped block entirely**. That row is the control that separates
the three ways "the loops stopped mattering" can happen:

| pattern | reading |
|---|---|
| CE(0) ≫ CE(1) ≈ CE(K) | loops did real work and one application now suffices — **the hypothesis** |
| CE(0) ≈ CE(1) ≈ CE(K) | the block learned to be the identity — redundant, but never useful |
| CE(0) ≫ CE(1) ≫ CE(K) | depth still pays — loops are **not** redundant |

Without the k=0 row the first and second are indistinguishable, and the second
is the trivial minimiser of the distillation term in idea 2.

### The runs

| config | K | change |
|---|---|---|
| `stack_k1` | 1 | baseline: the same network, unlooped |
| `stack_k2` | 2 | |
| `stack_k4` | 4 | |
| `stack_k8` | 8 | gradient checkpointing on |
| `stack_k4_autodrop` | 4 → | drop a loop whenever CE(K−1) − CE(K) < 0.01 nats |
| `stack_k4_anneal` | 4 → 1 | K annealed linearly over steps 40%–80%: scaffolding, then removed |
| `stack_k4_distill` | 4 | + distil every k<K onto sg(h_K), from 30% of the run |
| `stack_k4_distill0` | 4 | the same from step 0 — the control for the trap below |
| `stack_k4_anytime` | 4 | + CE at every intermediate depth (makes an early exit legitimate) |

### Two confounds this design does NOT remove, and one control set that does

**1. Depth.** K=4 is not only "the same layer given more tries", it is also a
6-layer-deep computation against the baseline's 3. Deeper networks reach lower
loss per token regardless of any scaffolding story, so `stack_k1` vs
`stack_k4` cannot by itself separate "recurrence helps training" from
"depth helps, as usual". The control is an **untied** net with the same number
of layer applications and independent weights — which does **not fit the
budget at the headline width**: 1 pre + 4 distinct mid + 1 post at d_model 384
/ d_mlp 720 is 13.6M params, and forcing it under 10M would require d_mlp ≤
194, i.e. changing the width instead of only the tying.

So the control set is shipped at a reduced width where all three fit:

| config | params | layer applications | middle blocks |
|---|---|---|---|
| `stack_small_k1` | 6,273,152 | 3 | 1, applied once |
| `stack_small_k4` | 6,273,152 | 6 | 1, applied 4x (tied) |
| `stack_small_untied4` | 8,351,744 | 6 | 4, independent |

`stack_small_k4` and `stack_small_untied4` are **exactly FLOP-matched**
(54,804,480 FLOPs/token, fwd+bwd) and differ only in whether the four middle
layers share weights. `k1 → k4` is the effect of extra applications at fixed
parameters; `k4 → untied4` is the price of tying at fixed compute. Not in the
default plan — run with
`python3 run_all.py --experiments stack_small_k1,stack_small_k4,stack_small_untied4`.

**2. Gradient statistics.** The looped layer accumulates gradient from K
different inputs per step, which is a variance reduction on that layer's
update — closer to "a larger batch for one layer" than to "iterative
computation". Adam removes the *scale* part of this confound (its update is
per-parameter scale-invariant, so a uniformly K-times-larger gradient changes
nothing), but not the variance part. No control for it is run here; it stays
an open alternative explanation for any per-token speedup, and the report must
name it rather than claim the iterative-refinement mechanism by default.

### Design risk, stated in advance

**The distillation term's global minimum is the loop block becoming the
identity.** `1 − cos(h_k, sg(h_K))` is exactly zero when `f = id`, at which
point the loops are perfectly "redundant" and have never computed anything.
Confirmed as an exact zero by smoke test [6]. Two guards: `distill_start_frac`
delays the term until the loops have already learned to do something (0.3 for
`stack_k4_distill`), and `stack_k4_distill0` runs it from step 0 as the
control that shows what happens without the delay. `rel_step` per k and the
k=0 CE row are the detectors.

### Predictions

1. **Per token, K>1 beats K=1 early and the gap closes later.** The premise is
   that looping helps *while the layer is still weak*. If K=4 is not ahead of
   K=1 within the first few M tokens, idea 1 is wrong at this scale.
2. **Per FLOP, K=1 wins unless the per-token gap exceeds 1.40x** (K=4) / 1.94x
   (K=8). This is the number that decides whether looping is a real
   accelerator or just compute spent early.
3. **`gap_1_K` shrinks over training** if the redundancy story holds. If it is
   flat or growing at 30M tokens, the loops are not scaffolding — they are
   doing work the single application cannot do, which contradicts idea 1 and
   supports the original task's premise instead.
4. **K=8 will not be 2x K=4.** With one layer per application and no per-step
   conditioning, returns should flatten; where it flattens is the saturation
   point E1–E8 were trying to push out.
5. **`stack_k4_distill0` degenerates to a near-identity loop** (`rel_step` → 0,
   CE(0) ≈ CE(4)), while `stack_k4_distill` does not.

### Outcome (K=1, 2 and 4; K=8 was configured but never run)

Run 2026-08-24 on a Kaggle T4, fp16, 30M-token probes. **These are the first
CE-anchored models in the project** — §8.7's largest hole is closed. All three
are real language models, far below the unigram floor of 7.5476 nats.

### Headline: the hypothesis does not hold

| | K=1 | K=2 | K=4 |
|---|---|---|---|
| final val CE (262k subset) | 4.5760 | **4.5530** | 4.5538 |
| full-val CE at best k | 4.6284 | **4.6060** | 4.6072 |
| full-val ppl / bpb | 102.35 / 1.6184 | **100.08 / 1.6106** | 100.21 / 1.6110 |
| best k | 1 | 2 | 4 |
| PFLOPs | 1.900 | 2.155 | 2.667 |
| wall-clock | 461s | 529s | 659s |

K=2 beats K=1 by **0.023 nats** for 1.13x the FLOPs. K=4 buys **-0.0009 nats**
over K=2 for a further 1.24x. Looping is, at this scale and budget,
approximately free of benefit and definitely not free of cost.

### Prediction 1 — REFUTED, and refuted in the opposite direction

The premise was that looping helps *while the layer is still weak*. It does
the reverse: **K=1 leads early, and higher K is monotonically worse the
earlier you look.**

| tokens (M) | 2.46 | 4.92 | 7.37 | 9.83 | ... | 30.02 |
|---|---|---|---|---|---|---|
| K=1 | **6.2729** | **5.7245** | **5.4445** | 5.2533 | | 4.5760 |
| K=2 | 6.2895 | 5.7468 | 5.4553 | **5.2470** | | **4.5530** |
| K=4 | 6.3544 | 5.7835 | 5.4900 | — | | 4.5538 |

K=2 does not overtake K=1 until ~9.8M tokens; K=4 is still behind K=1 at
7.4M. The extra applications are a **liability during exactly the phase the
hypothesis said they would help**, and only become a (marginal) asset once the
layer is already competent.

**Mechanism, measured.** An untrained looped block does not give the layer
more attempts at the answer; it compounds whatever the near-random map does.
The early transient degrades monotonically in K:

| at step 21 | K=1 | K=2 | K=4 | K=8 |
|---|---|---|---|---|
| std_ratio (1.0 healthy, <0.05 collapsed) | 0.1886 | 0.1230 | 0.0727 | **0.0365** |
| deepest state_norm at step 41 | 5.00 | 8.10 | 23.23 | **57.55** |

K=8 is in near-total batch collapse at step 21 with a residual stream norm of
57. Every run recovers, but the deeper ones spend their early budget climbing
out of a hole the shallow one never falls into.

### Prediction 3 — REFUTED. The loops do not become redundant; they become MORE load-bearing

`gap_1_K` (what all the extra applications still buy, in nats) grows
monotonically throughout training, in both looped runs:

| tokens (M) | 2.46 | 7.37 | 12.29 | 19.66 | 27.03 | 30.02 |
|---|---|---|---|---|---|---|
| K=2 | 0.0446 | 0.0690 | 0.1175 | 0.1596 | 0.1786 | **0.1873** (4.2x) |
| K=4 | 0.1268 | 0.2671 | — | — | 0.5753 | **0.5930** (4.7x) |

**This kills idea 1's follow-on.** The model does not learn to do in one
application what it needed several for; it learns to *spread* the computation
across the applications and depends on them more as it improves. There is
nothing to drop. `stack_k4_autodrop` and `stack_k4_anneal` are therefore
predicted to lose CE when they cut K, and `stack_k4_distill` will be fighting
the model's own learned use of depth rather than accelerating it.

The **k=0 control rules out the trivial reading**: this is not a loop that
learned the identity. For K=4, CE(0) - CE(1) = **1.019 nats** and rel_step at
k=1 is 0.50. The block does substantial work; the later applications do real,
non-redundant additional work.

### Prediction 2 — CONFIRMED. Per FLOP, the baseline wins everywhere

Tokens-to-target and the FLOPs to get there, K=2 against K=1:

| target CE | 6.00 | 5.50 | 5.00 | 4.70 | 4.60 | 4.58 |
|---|---|---|---|---|---|---|
| speedup per token | 0.98x | 0.98x | 1.03x | 1.05x | 1.07x | 1.10x |
| efficiency per FLOP | 0.86x | 0.87x | 0.91x | 0.92x | 0.95x | **0.97x** |

The per-token advantage never reaches the 1.13x it would need to break even on
compute. It is *rising* — 0.86x to 0.97x — so a longer run might cross over,
which is the one open door left for the idea and the reason to spend the full
100M budget on `stack_k1` vs `stack_k2`.

### Prediction 4 — CONFIRMED. Saturation sits between K=2 and K=4

K=4 is not better than K=2 (-0.0009 nats for 1.24x the compute). And every
model's optimum k is **exactly its training K**, with a clean U on either
side — no free extrapolation to deeper inference:

| k | 0 | 1 | 2 | 3 | 4 | 5 | 8 | 12 |
|---|---|---|---|---|---|---|---|---|
| `stack_k1` | 5.4973 | **4.6284** | 4.8049 | 5.0987 | 5.3796 | 5.6316 | 6.2502 | 6.8393 |
| `stack_k2` | 5.7908 | 4.7876 | **4.6060** | 4.6752 | 4.8221 | 4.9940 | 5.4954 | 6.0350 |
| `stack_k4` | 6.1446 | 5.1792 | 4.7810 | 4.6401 | **4.6072** | 4.6307 | 4.8455 | 5.2062 |

This is the saturation curve §6 set out to defeat, now measured in our own
setting for the first time — and it saturates by K≈2–4 at 10M params / 30M
tokens.

### Caveat that bounds the K=8 conclusion

All runs share `lr=1e-3` and a K-independent init, by design (§Two confounds),
so that K is the only difference. But the transient table above shows the
shared setting is *not* neutral across K: it is progressively harsher the
deeper the effective network. K=8's result will therefore be a lower bound on
what K=8 can do, not a verdict on it. Separating "looping hurts" from
"looping needs a smaller LR / depth-scaled init" needs an LR sweep at fixed K,
which has not been run.


---

## E10: `stack_compress_*` — can one application do what four were doing?

**Pre-registered before running**, on top of E9's completed K=1/2/4 results.

### The idea (user's)

E9 showed the loops never become redundant on their own — `gap_1_K` *grows*.
So stop waiting for it: let the model saturate at K=4, freeze it, and then
**train it to reproduce its own depth-4 predictions using a single
application**. If that succeeds, the loops were a training device after all:
you pay K=4 during training and ship a K=1 model.

### Why the teacher must be frozen

The E9 variant `stack_k4_distill` uses a live self-teacher with a stop-grad.
Stop-grad blocks the gradient through the target but **not** the effect of the
shared weights: the student term updates the same parameters the teacher reads,
so the loss can be reduced by *degrading the depth-4 branch* toward the shallow
one instead of lifting the shallow branch toward it. A frozen copy fixes the
target at the saturated quality level and removes that escape route entirely.
Smoke test [16] pins the teacher's immutability and confirms self-KL = 0 at
matched depth.

Distillation is on the **output distribution** (KL, Hinton T² scaling), because
"match the predictions from itself" is a statement about predictions, not
hidden states.

### The runs

| config | student | teacher | init from | asks |
|---|---|---|---|---|
| `stack_compress_k1` | K=1 | `stack_k4` @ k=4 | `stack_k4` | can 1 application replace 4? |
| `stack_compress_k2` | K=2 | `stack_k4` @ k=4 | `stack_k4` | can 2 replace 4? (easier target, makes it a curve) |
| `stack_compress_k1_fromk1` | K=1 | `stack_k4` @ k=4 | `stack_k1` | does the deep model's signal push an already-good shallow model further? |
| `stack_k1_60m` | K=1 | — | — | **the control**: plain CE at the same 60M total budget |

All compression runs are 30M tokens on top of `stack_k4`'s 30M, so
**60M tokens total** — which is why `stack_k1_60m` exists and why
`compare.py` now charges every run for tokens and FLOPs it *inherited*
(`tokens_total` / `flops_total`). Without that, compression would look free.

### The number to beat, and the ceiling on the payoff

From E9's full-val sweep: `stack_k4` scores **5.1792** at k=1 and **4.6072** at
k=4, so the compression has **0.572 nats** to close. But `stack_k1` trained
from scratch already reaches **4.6284**. So:

- total success (student at K=1 reaches 4.6072) is worth **0.021 nats** over
  plain K=1 training;
- the experiment is therefore **not** worth running for the perplexity.

It is worth running for the question underneath it: **is the depth-4
computation expressible in one application at all?** That separates recurrence
buying *expressivity* from recurrence buying *optimisation*, and E9 cannot
answer it. The answer also transfers: if depth-K work compresses into one
application here, the same recipe applies wherever the K-vs-1 gap is larger.

### Predictions

1. **A residual gap will survive.** E9's `gap_1_K` grew monotonically
   (0.127 → 0.593 for K=4), i.e. the depth-4 function became *less* like
   anything depth-1 can do as training went on. So `stack_compress_k1` should
   close much of the 0.572 nats but not all of it. Full closure would overturn
   E9's reading and mean the extra loops were doing compressible work.
2. **`stack_compress_k2` closes more of the gap than `stack_compress_k1`** —
   two applications are a strictly richer function class than one.
3. **Pure distillation (`ce_weight = 0`) is capped by the teacher** and lands
   at or slightly above the teacher's 4.6072; the CE term is what allows a
   student to pass its teacher.
4. **Against `stack_k1_60m`, the compressed model wins by at most ~0.02 nats,
   and may simply tie.** The teacher is only 0.021 nats better than a
   scratch-trained K=1 model, so there is very little to transfer. A win
   larger than that would have to come from distillation's regularisation
   effect rather than from the teacher's extra quality.
5. **`teach_agree` (student/teacher top-1 match) plateaus well below 1.0.**
   If it approaches 1.0 while CE stays behind, the student is matching the
   teacher's argmax but not its calibration.

### Outcome — compression works, and is still the wrong thing to do

Run 2026-08-24, 30M tokens on top of `stack_k4`'s 30M (60M total). All figures
on the shared 262k-token validation subset.

| run | inference K | total tokens | val CE | ppl | bpb |
|---|---|---|---|---|---|
| `stack_k4` (the frozen teacher) | 4 | 30M | 4.5551 | 95.12 | 1.5928 |
| `stack_compress_k1` | 1 | 60M | 4.4643 | 86.86 | 1.5611 |
| `stack_compress_k2` | 2 | 60M | 4.4370 | 84.52 | 1.5515 |
| **`stack_k1_60m`** (control) | **1** | **60M** | **4.3328** | **76.16** | **1.5150** |

#### The compression itself succeeded

The student had 0.5928 nats to close (teacher 5.1479 at k=1 vs 4.5551 at k=4).
It closed all of it and passed the teacher by 0.0908 nats — **one application
of the block now does more than four were doing**. Taken alone this reads as a
clean win for the hypothesis.

#### The control destroys it

`stack_k1_60m` — the same architecture at K=1, plain cross-entropy, no
teacher, same 60M tokens — reaches **4.3328**, beating the compressed student
by **0.1315 nats (14.1% perplexity)** while burning **0.83x** the FLOPs.

So the student did not surpass its teacher because distillation transferred
anything. It surpassed it because it got another 30M tokens, and it would have
surpassed it by *more* with no teacher at all. **The distillation term was a
net drag of 0.13 nats.**

The mechanism is plain in the numbers: the teacher is frozen at 4.5551 while
the student sails past it. Distilling toward a target the student has already
overtaken pulls it back toward a worse function. A frozen teacher is the right
instrument for asking whether the depth-4 computation is *expressible* at
depth 1 — it is — but it is the wrong training signal the moment the student
outgrows it.

#### Against the pre-registered predictions

| # | prediction | outcome |
|---|---|---|
| 1 | a residual gap survives; depth-4 will not fully compress into depth-1 | **WRONG** — fully closed, and passed by 0.09 nats |
| 2 | K=2 closes more of the gap than K=1 | **RIGHT** — 4.4370 vs 4.4643 |
| 3 | pure distillation is capped by the teacher | untested (`ce_weight=0` not run) |
| 4 | compressed beats the control by ≤0.02 nats, or ties | **WRONG, and in the worse direction** — it *loses* by 0.13 |
| 5 | `teach_agree` plateaus below 1.0 | logged; not yet analysed |

Prediction 1 being wrong is the interesting part, and it revises E9's reading.
E9 inferred from `gap_1_K` growing that the deep computation was becoming
*less* expressible at depth 1. That inference was wrong: the gap grows because
nothing was *asking* depth-1 to be good, not because depth-1 is incapable.
Given an explicit target, one application reproduces what four were doing.
**Recurrence here buys optimisation, not expressivity.**

#### `stack_compress_k2` is dominated

At 4.4370 it is worse than the K=1 control *and* costs more at inference. It
is beaten on both axes simultaneously and has no case.

#### The result that dwarfs everything else in this project

| intervention | Δ CE | FLOP cost |
|---|---|---|
| double the tokens (K=1, 30M → 60M) | **+0.2432** | 2.00x |
| add loops (30M, K=1 → K=2) | +0.0230 | 1.14x |

**Data is worth 10.6x what looping is worth**, at comparable cost, and per
PFLOP tokens still win (0.128 vs 0.089 nats/PFLOP). Every loop-side effect
measured in this project is small next to simply training on more text. This
is the strongest practical argument against the whole direction, and it is
consistent with §3b: if looped depth is compressible, extra applications are
not adding capacity, so there is nothing for them to convert compute into.

#### Incidental: a noise floor

`stack_k4` was retrained from scratch in this session (fresh Kaggle session,
empty working dir) with the identical seed and data order, and landed at
4.5551 against the earlier run's 4.5538 — **0.0013 nats of fp16
nondeterminism**. That bounds the noise: E9's 0.0230-nat looping effect is
~18x it, and E10's 0.1315-nat result ~100x. Neither is noise.
