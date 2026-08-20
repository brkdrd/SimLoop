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
