# SimLoop

Looped (weight-tied) Qwen3-style transformer trained with SimSiam-style
loop consistency. See `CLAUDE.md` for the full task constraints and design
rationale. 9.44M params (vocab 16k, d=384, 2-layer block), budget ≤10M.

## Pipeline

```bash
pip install -r requirements.txt

# 1. tokenizer (byte-level BPE 16k, trained on train-side docs only)
python3 train_tokenizer.py

# 2. tokenize FineWeb sample-10BT -> data/{val_000,train_*}.bin + meta.json
#    (first 2000 docs = val holdout, taken before anything else)
python3 prepare_data.py

# 3. train (phase 1: siamese loop-consistency only; token cap enforced)
python3 train.py --config configs/phase1_ssl.json

# 4. evaluate: val ce/ppl/bpb + diagnostics as a function of loop count k
python3 eval.py --ckpt out/phase1_ssl/best.pt

# 5. abstraction probe (within- vs across-category cosine per loop)
python3 probe.py --ckpt out/phase1_ssl/best.pt

# CPU smoke test (no data / GPU needed)
python3 tests/smoke.py
```

## Layout

- `simloop/model.py` — the model: one looped block (RMSNorm, RoPE, SwiGLU, GQA, QK-norm), tied embeddings
- `simloop/losses.py` — consistency loss + fallback terms (VICReg var/cov, progress hinge; default off) + collapse diagnostics
- `simloop/data.py` — uint16 shard reader (random windows for train, deterministic tiling for eval)
- `train.py` / `eval.py` / `probe.py` — entry points
- `configs/` — one JSON per experiment
