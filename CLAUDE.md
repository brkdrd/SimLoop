# SimLoop — looped transformer with SimSiam-style loop consistency

## 1. What this repo is

Solution to a research test task on **looped (weight-tied recurrent) transformers**.
The original task statement is in Russian; the binding content is reproduced below in full detail.
Treat section 2 (constraints) as hard requirements — violating any of them invalidates the submission.

### Context given in the task

- Reference looped models: **Ouro**, **EBT** (energy-based transformers), **Huginn** (recurrent-depth).
- A looped transformer applies the *same* block of a few layers many times. Motivation:
  - more FLOPs per parameter,
  - an inductive bias toward reasoning — the model is forced to memorize less and compute more,
  - recurrence natively expresses iterative algorithms.
- **The stated problem to attack:** current methods use *few* loops (4 in Ouro, 2 in "Loop the Loopies"),
  and gains **saturate** when you loop more (e.g. past ~10 in Huginn). The revived **DEQ** direction
  backprops through a fixed point and therefore *rewards fast convergence* — after convergence all
  further compute is wasted. This is framed as the fundamental limit on FLOPs-per-parameter scaling.
- **Our job:** find a method that permits *many* loops, so a fixed-size model extracts as much useful
  computation as possible.

### The ask, verbatim in substance

Pretrain a looped transformer for next-token prediction on FineWeb. Small model, small token budget.
Base it on Qwen3 architecture and modify as needed. **More loops is better.** Optionally implement
early exit (e.g. Q-exit). Goal: **lowest validation perplexity, achieved via a large number of loops.**
Design space is deliberately unconstrained — looping schemes, normalizations, exploration during
loops, etc.

## 2. Hard constraints

| Constraint | Value |
|---|---|
| Parameters | **≤ 10M** (assume this *includes* embeddings and LM head — be conservative) |
| Training tokens | **≤ 100M** |
| Data | **FineWeb** (HF `HuggingFaceFW/fineweb`, a `sample-10BT`-style subset is fine) |
| Objective | next-token prediction (causal LM) |
| Base architecture | Qwen3 (RMSNorm, RoPE, SwiGLU, GQA, QK-norm), modified |
| Primary metric | validation perplexity / bits-per-byte |

## 3. Deliverables

1. **GitHub repo** (remote already set: `https://github.com/brkdrd/SimLoop`) containing at minimum:
   - a script to launch training,
   - a script to evaluate a trained checkpoint.
2. **Report** (TeX or Markdown) with:
   - detailed description of *every* experiment, including failed ones,
   - the final architecture,
   - analysis of *why* this particular design wins,
   - an argument for **why the method also works at larger scale**.
     Explicitly called out as a *bad* example: adding a large learnable value-embedding matrix —
     its benefit dies quickly as parameters and training budget grow. Any component whose usefulness
     shrinks with scale must be rejected or justified.
3. **Best checkpoint pushed to a public Hugging Face repo.**

## 4. Grading criteria (from the task)

1. **Idea quality** — can we generate good ideas.
2. **Execution** — can we implement and *verify* them.

Explicit warnings in the task, which are effectively instructions for how to work in this repo:

- Do not get lost in agent-written code. Everything that happens in a session must be tracked.
  "Modern LLMs can solve hard open math problems but will happily grab the wrong tokenizer or
  forget to save a checkpoint."
- Do not use LLMs to *generate the core ideas* — they are not good at it yet. Ideas come from the
  user's own background; the agent's job is analysis, criticism, implementation and verification.
- Do not front-load a literature review. Reason from first principles first, read papers second.
- **A negative result with good analysis of all the negatives is a good result.** Never fabricate or
  flatter a result; report what actually happened.

## 5. Known traps — check these every time

- **Tokenizer / parameter budget.** Qwen3's tokenizer has ~151,936 tokens. At d_model=384 the
  embedding alone is ~58M params — 6x over budget. We must use a **small vocabulary** (target
  8k–32k, e.g. a BPE trained on FineWeb) with **tied input/output embeddings**. Budget the embedding
  matrix *first*, then spend what remains on the looped block.
- **Perplexity is tokenizer-dependent.** Since we use a custom vocab, always also report
  **bits-per-byte** so numbers are comparable across configs and to outside work.
- **Checkpointing.** Save periodically, save the best-by-val checkpoint, save optimizer state,
  save the exact config + tokenizer alongside. A run that finishes with no artifact is a lost run.
- **Determinism / seeds.** Fixed seed, logged. Fixed val split, never touched during training.
- **FLOP-matched comparisons.** Any method that costs extra forward passes must be compared against
  baselines at matched FLOPs and matched wall-clock, not only at matched tokens/steps. Report both.
- **Data leakage.** Val shard must be disjoint from train shards, held out before shuffling.
- **Backprop through K loops** of an L-layer block = K·L layers of activations. Use gradient
  checkpointing and/or truncated backprop through the loop dimension (Huginn-style).

## 6. Architecture direction: SimLoop

The idea we are pursuing (user's own, from SimSiam):

> Train the model so that predictions for **two augmented versions of the input** agree, where the
> two branches differ by **one loop**. Instead of SimSiam's separate MLP predictor, the **predictor
> is one additional application of the transformer block itself**, with a stop-gradient on the target
> branch.

Guiding principle (why this should beat DEQ/fixed-point objectives):

> We want the loop operator to be **contractive in nuisance directions** (augmentation / injected
> noise) and **non-contractive along the task-relevant trajectory**. Fixed-point objectives contract
> *everything*, which is exactly why compute saturates. Cross-view matching contracts only the
> augmentation-induced difference, so depth stays useful.

**Anti-goal to guard against at all times:** any variant of the loss that is minimized by the block
becoming **idempotent** (f∘f = f). That is the saturation failure mode the task asks us to defeat.
Whenever a loss/regularizer is proposed, ask: "is this zero if the loop converges to a fixed point?"
If yes, it is the wrong loss.

**Mandatory diagnostics for every run** (these are the evidence, not the ppl number alone):
- val ppl / bpb **as a function of loop count K** (the headline plot: baseline saturates, ours does not),
- cosine similarity and ‖z_{k+1} − z_k‖ across k (progress per loop),
- effective rank / per-dimension std of L2-normalized states (SimSiam collapse detector),
- Jacobian spectral radius of the loop map, split by subspace if feasible.

## 7. Repo conventions

- Python, PyTorch. Keep the model definition in one readable file; no framework sprawl.
- Every experiment gets a config file and a logged run; results land in the report as they happen.
- Prefer small, fast, reproducible ablations over one big run.
- Training hardware is not local (no CUDA device in this WSL environment) — code must run on a
  single rented GPU and be launchable from a single script.

---

# 8. Experimental record — synthesis for the report

Per-experiment detail (setup, logs, tables) lives in `REPORT.md`. This section
holds the **cross-cutting observations** that the report should be built
around, with the evidence attached to each. Written 2026-08-23, after E8, when
the SSL-only direction was suspended for time.

## 8.1 What was actually run

All runs: 9,439,360 params, 16k BPE, FineWeb sample-10BT, seed 1337,
16,384 tokens/step, **10M-token probes only — the 100M budget was never spent**.

| id | config | change | outcome |
|---|---|---|---|
| E1 | `phase1_ssl` | pure consistency | collapsed by step 21, fixed point by ~800 |
| E2 | `phase1b_vicreg` | + var 25 / cov 1 / progress hinge | no collapse; saturating k-curve; no content |
| E3 | `phase1c_mlp_predictor` | SimSiam MLP predictor | **never run** |
| E4 | `phase1d_loopce` | + maximize CE(z_n, z_n+1) | collapsed; term caused it |
| E5 | `phase1e_sched` | + power-law depth schedule | collapsed, same curve as E1/E4 |
| E6 | `phase1f_guarded` | E5 + var/cov | **never run** (superseded) |
| E7 | `phase2_allsteps` | all-step gradients, hill schedule, logkl | no collapse; idempotence defeated; flat CE |
| E8 | `phase2_inputaug` | input-side augmentation | contraction measured; period-3 limit cycle |
| — | `base_ce` | CE-only baseline | **never run** |

## 8.2 Principal finding: three degenerate maximizers of anti-idempotence

The strongest result in the project, and the one the report should lead with.
Three independent attempts to forbid `f∘f = f`, three different degenerate
solutions, all satisfying their own metric at or near its optimum:

| term | intended meaning | degenerate maximizer | evidence |
|---|---|---|---|
| displacement hinge `‖z_{n+1}−z_n‖` | states must move | a pure rotation | E2: term <0.3% of loss, never fired, yet k-curve saturated by k≈8 |
| `CE(softmax z_n, softmax z_{n+1})` | states must differ | a **constant vector** | E4: H reached 5.945 = 99.91% of ln 384 while KL fell 160x to 6.7e-6 |
| `log KL(z_n ‖ z_{n+1})` | states must diverge | a **period-3 limit cycle** | E8: KL up to 15.2 while `z_{n+3} ≈ z_n`; KL dips at n ≡ 2 mod 3; val CE and step_cos oscillate on the same period |

**Generalization: no measure of LOCAL dissimilarity between consecutive states
can force GLOBAL progress.** Every such term admits an orbit that never
converges and never improves. An anti-idempotence objective must be anchored
to the task — e.g. "CE at depth n+1 must beat CE at depth n" — which is only
definable once `ce_weight > 0`. This is a general claim about loop objectives,
not specific to SimLoop, and is the most transferable thing produced here.

Note the constant vector is reachable *because* RMSNorm preserves it — an
architecture-specific trap worth stating.

## 8.3 Batch collapse is cross-token; idempotence is cross-depth

Cleanly separated, with a three-point control. E1 (no depth term), E4 (flat CE
repulsion), E5 (scheduled repulsion at double weight) give std_ratio at step 81
of **0.048 / 0.046 / 0.050** — identical to within 0.005. E2, the only run with
a cross-token term, gives **0.939**.

**Depth-axis reweighting cannot fix a cross-token failure, however the schedule
is shaped.** Only var/cov (or a predictor, or CE) ever held std_ratio up.
Corollary for the report: four of eight runs collapsed, and every one of them
lacked a cross-token guard.

E2's own decomposition: covariance was 87% of the loss at step 1; var+cov
outweighed consistency 14x at step 21 — the step where E1 had already
collapsed. Consistency was traded away (−0.894 → −0.325) and re-earned
(−0.849) once var/cov were satisfied.

## 8.4 Contraction in nuisance directions: real, learnable, shallow

The one piece of positive evidence for the premise in §6. Measurable only in
E8, because only E8 injected the perturbation once (see §8.5). With p=0.1
dropout the expected branch cosine at z0 is (1−p) = 0.900:

| depth | 0 | 2 | 5 | 8 | 11 | 15 |
|---|---|---|---|---|---|---|
| divergence (1−cos) | 0.100 | **0.027** | 0.042 | 0.056 | 0.070 | 0.086 |

**Contracts 3.7x over the first two loops, then expands 3.2x over the next
thirteen.** It is learnable — the depth-2 cosine went 0.816 (step 81) → 0.973
(step 601). So the loop *can* be trained to contract nuisance; the property
simply does not persist with depth, which is the honest statement of how far
this got.

## 8.5 Methodological finding: E1–E7 had no input augmentation

`z0 = model.embed(x)` was **shared by both branches**; they diverged only via
ordinary transformer dropout resampled at every one of the K loop
applications. That is not the specified design ("two dropouts of the same
input"), and it makes contraction unmeasurable in principle — fresh nuisance
arrives faster than any contraction can remove it. It also explains E7's
`consist_cos` falling with depth (0.786 → 0.601) *despite* the schedule
weighting consistency more heavily at depth: noise accumulation outran the
schedule. Fixed in E8 via `aug_mode`. Report this as a real error found and
corrected, with the E7/E8 contrast as the evidence that it mattered.

## 8.6 Metric traps discovered (all cost real time)

- **Consistency is a negative-cosine loss.** `consist = −1.0` is *perfect*
  agreement, i.e. collapse. `best_metric: val_consistency` therefore selects
  the most collapsed checkpoint. Fixed via `val_obj`. Logs now also carry
  `consist_cos`.
- **Effective rank lies after collapse.** It is computed on centered states;
  once everything collapses to one direction the mean removes it and erank
  measures near-isotropic residual noise. E1 showed erank 100–200 while fully
  collapsed. `std_ratio` is the trustworthy detector; erank is only meaningful
  when std_ratio is healthy.
- **An untrained tied head puts val CE ABOVE uniform.** Every phase-1 run
  reports val CE ≈ 9.83–9.86 against ln(16384) = 9.7041, because the head
  receives no gradient when `ce_weight = 0`. **Perplexity from these runs
  bounds nothing about representation quality** — a point the report must make
  before quoting any phase-1 ppl number.
- **Uniform is the wrong reference; unigram is the floor.** Measured:
  uniform 9.7041 / ppl 16384 / bpb 3.3933; **unigram 7.5476 / ppl 1896.10 /
  bpb 2.6392**.
- **Beating unigram is itself a low bar** for a linear probe: the state
  contains the current token, and current→next (bigram) statistics are
  linearly decodable from *any* projection, including an untrained network's.
  Hence `probe_lm.py` ships a random-init control; **the control is the claim,
  not the unigram comparison.**

## 8.7 What was never established — hard limits on every claim

The report must state these plainly; they bound what can be concluded.

- **No CE-anchored model was ever trained.** `base_ce` never ran, so there is
  no reference perplexity, no ppl-vs-K curve for a working LM, and **no
  evidence about whether loop saturation even occurs at this scale**. The
  premise the whole project attacks was never verified in our own setting.
- **No FLOP-matched or wall-clock-matched comparison** exists (required by §5).
- **The linear probe never completed.** Partial signal only: mean CE 7.4277
  across depths {1,2,4,8,16} at step 123/1220, below the unigram floor —
  **but the random-init control never ran, so this is uninterpretable.** Do not
  present it as a positive result.
- **The 100M-token budget was never spent.** Every run was a 10M probe
  (611 steps). All conclusions are about early training only.
- **E3 (SimSiam MLP predictor) never ran**, so "predictor asymmetry alone
  fixes collapse" — the one hypothesis with direct external support — remains
  untested.
- **The abstraction hypothesis was never fairly tested.** Within- minus
  across-category cosine peaked at 0.0067 (E7, k=7) and was *negative* at every
  k in E8, always <1% of the ~0.5 baseline similarity. But a model never
  trained to predict anything has no reason to build semantic categories, so
  this is "untested", not "refuted".

## 8.8 Infrastructure that does work (reusable, worth stating)

Parameter budget verified at 9,439,360 ≤ 10M with tied 16k embeddings.
Val split held out before any shuffling: 1,539,803 tokens / 6,352,969 bytes /
4.126 bytes-per-token, from the first 2000 stream documents; train 105M tokens
disjoint. bpb reported alongside ppl throughout. Determinism verified — E1
reproduced bit-identically across three separate sessions (step 1 consist
−0.8936665058135986 every time). 16 smoke tests covering the loss terms,
shard writer, schedule, all-steps equivalence, and aug modes.
Timings, 10M tokens on a Kaggle T4: ~73 min single-pair, ~96–98 min all-steps.

## 8.9 If the direction is resumed

In priority order, from the evidence above:
1. `base_ce` first — nothing else is interpretable without it.
2. Anchor anti-idempotence to the task (CE at n+1 must beat CE at n); §8.2
   says every unanchored form fails.
3. Keep a cross-token guard in every configuration (§8.3).
4. Keep `aug_mode: "input"` so contraction stays measurable (§8.4, §8.5).
5. E3's predictor asymmetry is the cheapest untested hypothesis.

---

# 9. E9 — looping as a training accelerator (current direction)

Started 2026-08-23. A different question from §6, and the **anti-goal is
inverted**: here idempotence is the *success* criterion, not the failure mode.

## 9.1 The hypothesis (user's)

Running the same layer several times may make it **train faster** — the layer
is asked to produce in one application an output it is not yet good enough to
produce, and repeating the application lets it get there over several easier
steps. Two follow-ons: (a) once it learns to do the job in one application the
extra loops stop changing the output and can be **dropped**; (b) if that does
not happen on its own, train the *first* application to reproduce the depth-K
output (deep-to-shallow self-distillation).

**This is not progress on the §6 goal and must never be reported as such.**
§6 asks how to make many loops keep paying; E9 asks whether loops are a useful
piece of training scaffolding. If E9's loops do *not* become redundant, that
is a negative result for E9 and a positive one for §6.

## 9.2 Architecture and code

`simloop/stack.py` (`StackedLoop`), separate from `SimLoop` so E1–E8 stay
bit-reproducible. `embed → 1 layer → (1 looped layer)×K → 1 layer → tied head`,
**9,962,496 params**, d_model 384, d_mlp 720, dropout 0, same tokenizer/shards/
val split as E1–E8. `train_stack.py` / `eval_stack.py` / `compare.py`;
`tests/smoke_stack.py` (14 checks). `run_all.py` dispatches on the config's
`"arch"` key, so the Kaggle notebook is unchanged.

## 9.3 Invariants this experiment depends on

- **K is the only difference between runs.** Residual-init scaling counts
  parameter blocks, not loop applications, so K=1/2/4/8 start from
  bit-identical weights with the same seed and data order (smoke test [2]).
  Any change that makes init depend on K destroys the comparison.
- **k=0 must stay in every eval.** It bypasses the looped block, and it is the
  only thing separating "one application now suffices" from "the block learned
  the identity". The latter is the exact global minimum of the distillation
  term (smoke test [6] confirms it scores 0).
- **Report all four speed axes** (token / step / FLOP / wall-clock). Extra
  loops are cheap here only because the tied head is a fixed 12.6 MFLOP/token
  and one layer application is 8.5 — K=4 costs just 1.40x K=1. That ratio
  moves toward K at larger d_model, so it is a scale caveat, not a free lunch.

## 9.4 Result (2026-08-24, K=1/2/4 at 30M tokens; K=8 pending)

**The hypothesis in §9.1 is refuted so far, in the opposite direction.**
Detail and tables in REPORT.md; the load-bearing facts:

- **Looping hurts early and helps marginally late.** K=1 leads until ~9.8M
  tokens; higher K is monotonically worse the earlier you look. Final CE
  4.5760 / 4.5530 / 4.5538 for K=1/2/4 — K=2 buys 0.023 nats for 1.13x FLOPs,
  K=4 buys nothing over K=2 for a further 1.24x.
- **Mechanism: the early transient degrades monotonically in K.** std_ratio at
  step 21 is 0.189 / 0.123 / 0.073 / 0.037 for K=1/2/4/8, with the deepest
  state_norm reaching 57 at K=8. An untrained looped block compounds a
  near-random map rather than giving the layer more attempts.
- **The loops never become redundant — they become MORE load-bearing.**
  `gap_1_K` grows monotonically, 4.2x for K=2 and 4.7x for K=4 over the run.
  There is nothing to drop, so auto_drop/anneal should lose CE and the
  distillation idea would be fighting the model's learned use of depth.
- **Not the trivial identity loop:** CE(k=0) - CE(k=1) = 1.019 nats at K=4.
  The k=0 control earned its place.
- **Saturation is real and sits at K≈2-4** at this scale. Every model's best
  k is exactly its training K, with a U-shape either side.

Caveat: shared lr=1e-3 and K-independent init are progressively harsher at
larger K, so K=8 gets a lower bound, not a verdict. An LR sweep at fixed K is
the missing control.

The one open door: the per-FLOP efficiency of K=2 vs K=1 rises through the run
(0.86x -> 0.97x) without crossing 1.0. Running that pair at the full 100M
budget is the cheapest way to find out whether it ever does.

## 9.5 E10 result (2026-08-24): compression works, and is the wrong move

Frozen K=4 teacher, student trained to reproduce its depth-4 predictions.

- **The compression succeeds.** Student at K=1 closes the whole 0.5928-nat
  gap and passes the teacher by 0.0908. One application does what four were
  doing.
- **The control kills it.** `stack_k1_60m` (plain K=1, same 60M tokens, no
  teacher) reaches 4.3328 vs the student's 4.4643 — distillation cost
  **0.1315 nats**. The teacher is frozen at 4.5551 while the student sails
  past it, so the KL term drags it back toward a worse function.
- **This revises E9.** `gap_1_K` growing did NOT mean the deep computation was
  becoming inexpressible at depth 1; it grew because nothing was asking
  depth-1 to be good. Recurrence buys optimisation, not expressivity.
- **The dominant effect is data.** Doubling tokens: +0.2432 nats. Adding
  loops: +0.0230. Data is 10.6x looping at comparable cost, and wins per
  PFLOP too. Spend the remaining budget on tokens, not on K.
- **Noise floor measured:** stack_k4 retrained from scratch, same seed, landed
  0.0013 nats away (fp16 nondeterminism). Both effects above are far above it.

## 9.6 First CE-anchored models in the project

Every E9 run is plain next-token prediction, which closes the biggest hole in
§8.7: E1–E8 produced no reference perplexity at all. Whatever E9 concludes,
its K=1 run is the `base_ce` number §8.9 asked for first.
