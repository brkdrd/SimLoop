#!/usr/bin/env python
"""Package a trained checkpoint and push it to a public Hugging Face repo.

    python3 upload_hf.py --ckpt out/stack_k2/best.pt --repo-id <user>/simloop
    python3 upload_hf.py --ckpt out/stack_k2/best.pt --repo-id x/y --dry-run

What gets uploaded:
  model.safetensors     weights only -- the optimizer state is stripped
  config.json           the exact StackConfig + TrainConfig the run used
  tokenizer.json        the 16k BPE the checkpoint was trained with
  eval_results.json     the full-val sweep, copied verbatim
  simloop/              the model code, copied from this repo so the
                        checkpoint is loadable without cloning it
  load_example.py       runnable 10-line loader
  README.md             model card, GENERATED FROM eval_results.json

The card is generated rather than written by hand on purpose: every number in
it comes out of the eval artifact, so it cannot drift from what was measured.
If eval_results.json is missing the card says so instead of inventing numbers.
"""

import argparse
import glob
import json
import math
import os
import shutil
import tempfile

import torch

from simloop.stack import StackConfig, StackedLoop

CARD = """---
license: apache-2.0
datasets:
  - HuggingFaceFW/fineweb
language:
  - en
library_name: pytorch
tags:
  - looped-transformer
  - weight-tying
  - recurrent-depth
  - small-language-model
---

# {name}

A **looped** (weight-tied recurrent) Qwen3-style transformer trained from
scratch on FineWeb under a hard budget of **<= 10M parameters** and
**<= 100M training tokens**.

One middle block is applied **K = {k_train}** times; the layers around it are
ordinary unlooped layers:

```
embed -> [{n_pre} layer] -> ( {n_loop} looped layer ) x K -> [{n_post} layer] -> RMSNorm -> tied head
```

| | |
|---|---|
| parameters | **{params:,}** (incl. embeddings, input/output tied) |
| d_model / d_mlp | {d_model} / {d_mlp} |
| heads (GQA) | {n_heads} query / {n_kv} key-value, head_dim {head_dim} |
| context | {seq} tokens |
| vocabulary | {vocab:,} byte-level BPE trained on FineWeb |
| training tokens | {tokens:,} |
| primitives | RMSNorm, RoPE, SwiGLU, GQA, QK-norm |

## Results

{results}

`k` is the number of applications of the looped block at inference. The model
is weight-tied, so **any k can be run**; the table is a single checkpoint
evaluated at every depth.

{verdict}

## Usage

```python
import torch
from simloop.stack import StackConfig, StackedLoop

ck = torch.load("model.pt", map_location="cpu", weights_only=False)
model = StackedLoop(StackConfig(**ck["model_cfg"]))
model.load_state_dict(ck["model"]); model.eval()

ids = torch.tensor([[1, 2, 3]])            # from tokenizer.json
logits = model(ids, K={k_train})           # try other K: the block is tied
```

See `load_example.py`. The tokenizer is a `tokenizers` BPE:
`Tokenizer.from_file("tokenizer.json")`.

## Honest limitations

- Trained on {tokens:,} tokens at ~10M parameters. It is a research artifact
  for studying looped depth, **not** a useful general-purpose language model.
- Perplexity is tokenizer-dependent; **bits-per-byte** is the comparable
  number and is reported above.
- The looped block **saturates**: past the depth listed as best above, extra
  applications make cross-entropy worse, not better. This is measured, not
  assumed, and is the central finding of the project.
- English-only, no instruction tuning, no safety filtering beyond FineWeb's.

Full experimental record, including every failed experiment:
https://github.com/brkdrd/SimLoop
"""


def results_table(ev, bpt_note=True):
    if not ev:
        return ("*No `eval_results.json` alongside the checkpoint, so no "
                "measured numbers are quoted here.*", "")
    rows = ev.get("rows", [])
    head = ("| k | CE (nats) | perplexity | bits-per-byte |\n"
            "|---|---|---|---|\n")
    best = ev.get("best_k")
    body = ""
    for r in rows:
        star = " **<- best**" if r["k"] == best else ""
        bpb = f"{r['bpb']:.4f}" if r.get("bpb") is not None else "-"
        body += (f"| {r['k']} | {r['ce']:.4f} | {r['ppl']:.2f} | {bpb}{star} |\n")
    refs = ""
    if ev.get("unigram_ce"):
        u = ev["unigram_ce"]
        refs = (f"\nReference points on the same validation split: a "
                f"context-free **unigram** model scores CE {u:.4f} "
                f"(ppl {math.exp(u):.2f}); **uniform** over the vocabulary "
                f"scores CE {ev['uniform_ce']:.4f}.\n")
    verdict = ""
    if ev.get("verdict"):
        verdict = f"**Measured behaviour:** {ev['verdict']}\n"
    if ev.get("gain_first_loop") is not None:
        verdict += (f"\n- first application of the looped block buys "
                    f"**{ev['gain_first_loop']:+.4f}** nats (k=0 -> k=1)\n"
                    f"- all further applications buy "
                    f"**{ev['gain_extra_loops']:+.4f}** nats "
                    f"(k=1 -> k={ev['best_k']})\n")
    return head + body + refs, verdict


def find_best_run(work=None):
    """Pick the run with the lowest final validation CE.

    Searches this session's out/ and any attached Kaggle dataset, so it works
    whether the checkpoints are still live or were saved as a dataset."""
    roots = []
    for w in ([work] if work else []) + ["/kaggle/working", os.path.dirname(
            os.path.abspath(__file__)), "."]:
        roots.append(os.path.join(w, "out", "*"))
    for depth in ("*", "*/*"):
        roots.append(os.path.join("/kaggle/input", depth, "out", "*"))

    best, seen = None, set()
    for pat in roots:
        for d in sorted(glob.glob(pat)):
            if not os.path.isdir(d) or os.path.realpath(d) in seen:
                continue
            seen.add(os.path.realpath(d))
            log = os.path.join(d, "log.jsonl")
            ck = next((os.path.join(d, n) for n in
                       ("best.pt", "final.pt", "latest.pt")
                       if os.path.exists(os.path.join(d, n))), None)
            if not (os.path.exists(log) and ck):
                continue
            ce = None
            with open(log) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "val_ce" in r:
                        ce = r["val_ce"] if ce is None else min(ce, r["val_ce"])
            if ce is None:
                continue
            print(f"  {os.path.basename(d):28s} best val CE {ce:.4f}   {ck}")
            if best is None or ce < best[0]:
                best = (ce, ck, os.path.basename(d))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--auto", action="store_true",
                    help="find the lowest-val-CE run automatically")
    ap.add_argument("--work-dir", default=None,
                    help="where out/ lives (default: /kaggle/working, then the repo)")
    ap.add_argument("--repo-id", required=True, help="e.g. username/simloop")
    ap.add_argument("--name", default=None, help="title for the model card")
    ap.add_argument("--private", action="store_true",
                    help="the task asks for PUBLIC; this is only for rehearsal")
    ap.add_argument("--dry-run", action="store_true",
                    help="build the folder and print it, upload nothing")
    ap.add_argument("--out-dir", default=None, help="staging dir to keep")
    args = ap.parse_args()

    repo = os.path.dirname(os.path.abspath(__file__))
    if args.auto or not args.ckpt:
        print("scanning for trained runs:")
        found = find_best_run(args.work_dir)
        if not found:
            raise SystemExit(
                "no run with a checkpoint and a val record found. Train "
                "something first, or pass --ckpt explicitly.")
        ce, args.ckpt, run = found
        print(f"\n-> publishing '{run}' (val CE {ce:.4f}); "
              f"override with --ckpt if you want a different one\n")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if ck.get("arch") != "stack":
        raise SystemExit(f"{args.ckpt}: only arch=stack checkpoints are packaged")
    mcfg = StackConfig(**ck["model_cfg"])
    model = StackedLoop(mcfg)
    model.load_state_dict(ck["model"])       # verify the weights actually load
    n_params = model.num_params()
    if n_params > 10_000_000:
        raise SystemExit(f"refusing to publish: {n_params:,} params exceeds the "
                         f"10M budget the model card would claim")
    k_train = ck.get("K") or ck.get("train_cfg", {}).get("K", 1)
    tokens = ck.get("tokens_total", ck.get("tokens_seen", 0))

    src = os.path.dirname(os.path.abspath(args.ckpt))
    ev_p = os.path.join(src, "eval_results.json")
    ev = json.load(open(ev_p)) if os.path.exists(ev_p) else None
    if ev and ev.get("best_k") is not None:
        k_train = ev["best_k"]              # publish the depth that actually wins

    stage = args.out_dir or tempfile.mkdtemp(prefix="simloop_hf_")
    os.makedirs(stage, exist_ok=True)

    # weights only -- an optimizer state would triple the download for nothing
    clean = {"arch": "stack", "model": ck["model"], "model_cfg": ck["model_cfg"],
             "train_cfg": ck.get("train_cfg"), "K": k_train,
             "tokens_seen": ck.get("tokens_seen"), "tokens_total": tokens,
             "step": ck.get("step")}
    torch.save(clean, os.path.join(stage, "model.pt"))
    try:
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in ck["model"].items()},
                  os.path.join(stage, "model.safetensors"))
    except ImportError:
        print("[warn] safetensors unavailable; shipping model.pt only")

    json.dump({"arch": "stack", "model": ck["model_cfg"],
               "train": ck.get("train_cfg"), "K": k_train,
               "params": n_params, "training_tokens": tokens},
              open(os.path.join(stage, "config.json"), "w"), indent=2)

    for fname in ("tokenizer.json", "eval_results.json", "config.json"):
        p = os.path.join(src, fname)
        dst = ("run_config.json" if fname == "config.json" else fname)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(stage, dst))
        elif fname == "tokenizer.json":
            print(f"[warn] no tokenizer.json beside {args.ckpt} -- the upload "
                  f"will not be usable without it")

    pkg = os.path.join(stage, "simloop")
    os.makedirs(pkg, exist_ok=True)
    for f in ("__init__.py", "model.py", "stack.py"):
        shutil.copy(os.path.join(repo, "simloop", f), os.path.join(pkg, f))

    with open(os.path.join(stage, "load_example.py"), "w") as f:
        f.write('"""Minimal loader. Requires: torch, tokenizers."""\n'
                "import torch\n"
                "from tokenizers import Tokenizer\n"
                "from simloop.stack import StackConfig, StackedLoop\n\n"
                'ck = torch.load("model.pt", map_location="cpu", weights_only=False)\n'
                'model = StackedLoop(StackConfig(**ck["model_cfg"]))\n'
                'model.load_state_dict(ck["model"])\n'
                "model.eval()\n\n"
                'tok = Tokenizer.from_file("tokenizer.json")\n'
                'ids = torch.tensor([tok.encode("The capital of France is").ids])\n'
                'with torch.no_grad():\n'
                f'    logits = model(ids, K={k_train})\n'
                'print(tok.decode([int(logits[0, -1].argmax())]))\n')

    table, verdict = results_table(ev)
    card = CARD.format(
        name=args.name or f"SimLoop {mcfg.n_pre}+loop x{k_train}+{mcfg.n_post} ({n_params/1e6:.1f}M)",
        k_train=k_train, n_pre=mcfg.n_pre, n_loop=mcfg.n_loop, n_post=mcfg.n_post,
        params=n_params, d_model=mcfg.d_model, d_mlp=mcfg.d_mlp,
        n_heads=mcfg.n_heads, n_kv=mcfg.n_kv_heads, head_dim=mcfg.head_dim,
        seq=mcfg.max_seq_len, vocab=mcfg.vocab_size, tokens=tokens,
        results=table, verdict=verdict)
    with open(os.path.join(stage, "README.md"), "w") as f:
        f.write(card)

    total = sum(os.path.getsize(os.path.join(dp, f))
                for dp, _, fs in os.walk(stage) for f in fs)
    print(f"\nstaged {args.repo_id} in {stage}  ({total/1e6:.1f} MB)")
    for dp, _, fs in os.walk(stage):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            print(f"  {os.path.relpath(p, stage):28s} {os.path.getsize(p)/1e3:>9.1f} kB")
    print(f"\nmodel card: {n_params:,} params, K={k_train}, {tokens:,} tokens"
          + (f", best k={ev['best_k']} ce={ev['rows'][ev['best_k']]['ce']:.4f}"
             if ev else ", NO eval_results.json (card says so)"))

    if args.dry_run:
        print("\n--dry-run: nothing uploaded.")
        return
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token) if token else HfApi()
    api.create_repo(args.repo_id, repo_type="model", exist_ok=True,
                    private=args.private)
    api.upload_folder(folder_path=stage, repo_id=args.repo_id, repo_type="model")
    vis = "private" if args.private else "public"
    print(f"\nuploaded ({vis}): https://huggingface.co/{args.repo_id}")
    if args.private:
        print("!! the task requires a PUBLIC repo - flip it before submitting")


if __name__ == "__main__":
    main()
