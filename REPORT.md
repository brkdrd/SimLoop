# SimLoop — experiment log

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
