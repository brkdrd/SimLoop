# SimLoop

Looped (weight-tied) Qwen3-style transformers under a **≤10M parameter /
≤100M token** budget on FineWeb.

**Checkpoint:** [`brkdrd/simloop`](https://huggingface.co/brkdrd/simloop) — 9,962,496 params, 60M training
tokens, **validation perplexity 81.17 / 1.5374 bits-per-byte** on a held-out
FineWeb split (unigram floor: 1896.10 / 2.6392).
**Report:** [`REPORT.md`](REPORT.md) · **отчёт на русском:** [`REPORT.ru.md`](REPORT.ru.md)

**Finding: a looped block's K-step computation is not irreducibly deep — it
can be absorbed into a single application of the same weights.** Freezing a
saturated K=4 model and training it to reproduce its own depth-4 predictions
with **one** application closes the entire 0.5928-nat gap, and the student
ends past its teacher. Recurrence here buys *optimisation*, not
*expressivity* — which is a mechanism for the saturation that looped models
are known to hit.

The honest counterweight, kept in the report: as a training *recipe* this
loses to simply training the shallow model on the same budget. See
[`REPORT.md`](REPORT.md) — §0 summary, §3b the finding, §6 the scale argument,
§9 what further testing would settle. Part II is every experiment run,
including the failures.

Two lines of work live here:

- **E9 (current): is a looped layer a *training accelerator*?**
  `simloop/stack.py` — `embed → 1 layer → (1 looped layer)×K → 1 layer → tied
  head`, 9.96M params. The K=1, 2, 4, 8 runs share init, seed and data order,
  so K is the only difference, and `compare.py` reports learning speed per
  token, per step, per FLOP and per wall-clock minute.
- **E1–E8 (suspended): SimSiam-style loop consistency.** `simloop/model.py` —
  every layer inside the loop, self-supervised cross-view objective, 9.44M
  params. Findings in `REPORT.md`, Part II §E1–E8.

## Pipeline

```bash
pip install -r requirements.txt

# 1. tokenizer (byte-level BPE 16k, trained on train-side docs only)
python3 train_tokenizer.py

# 2. tokenize FineWeb sample-10BT -> data/{val_000,train_*}.bin + meta.json
#    (first 2000 docs = val holdout, taken before anything else)
python3 prepare_data.py

# 3a. E9: the whole sweep, data -> train -> eval -> compare (this is what
#     the Kaggle notebook runs)
python3 run_all.py                       # K = 1, 2, 4, 8 at 30M tokens
python3 run_all.py --full                # the same at the 100M budget

#  or one run at a time
python3 train_stack.py --config configs/stack_k4.json
python3 eval_stack.py  --ckpt out/stack_k4/best.pt   # ce/ppl/bpb vs k, incl. k=0
python3 compare.py --plot                            # learning-speed tables + curves.png

# 3b. E1-E8: the suspended self-supervised line
python3 train.py --config configs/phase1_ssl.json
python3 eval.py  --ckpt out/phase1_ssl/best.pt
python3 probe.py --ckpt out/phase1_ssl/best.pt

# CPU smoke tests (no data / GPU needed)
python3 tests/smoke.py && python3 tests/smoke_stack.py
```

## Layout

- `simloop/stack.py` — E9 model: unlooped pre/post layers around one looped block, tied embeddings
- `simloop/model.py` — E1–E8 model: every layer inside the loop (RMSNorm, RoPE, SwiGLU, GQA, QK-norm)
- `simloop/losses.py` — consistency loss + fallback terms (VICReg var/cov, progress hinge) + collapse diagnostics
- `simloop/data.py` — uint16 shard reader (random windows for train, deterministic tiling for eval)
- `train_stack.py` / `eval_stack.py` / `compare.py` — E9 entry points
- `train.py` / `eval.py` / `probe.py` / `probe_lm.py` — E1–E8 entry points
- `run_all.py` — one-command driver; dispatches on each config's `"arch"` key
- `configs/` — one JSON per experiment (`stack_*` = E9, `phase*` = E1–E8)

## Submission deliverables

| # | deliverable | status |
|---|---|---|
| 1 | repo with a training script and an evaluation script | `run_all.py` / `train_stack.py` / `eval_stack.py` / `compare.py` |
| 2 | report: every experiment, final architecture, why it wins, scale argument | `REPORT.md` — Part I summary, Part II full log · русское резюме: `REPORT.ru.md` |
| 3 | best checkpoint on a public Hugging Face repo | **published: [brkdrd/simloop](https://huggingface.co/brkdrd/simloop)** (`upload_hf.py --auto --repo-id <user>/simloop`) |

```bash
# the final runs (100M tokens each, the full budget)
python3 run_all.py --full --experiments stack_k1,stack_k2,stack_k4,stack_k8
python3 compare.py --plot

# package and publish the winner (--dry-run stages it without uploading)
python3 upload_hf.py --ckpt out/stack_k2/best.pt --repo-id <user>/simloop --dry-run
```

`upload_hf.py` strips the optimizer state, ships the model code alongside the
weights so the checkpoint loads without cloning this repo, and **generates the
model card from `eval_results.json`** rather than from prose, so no number in
it can drift from what was measured.
