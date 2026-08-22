#!/usr/bin/env python
"""One-command driver: data -> train -> eval -> verdict, for one or more
experiments. This is the file the Kaggle notebook calls, so all pipeline
logic lives here (in the repo, updated by git pull) rather than in notebook
cells, which go stale once pasted into Kaggle's editor.

  python3 run_all.py                       # E7 probe (10M tokens)
  python3 run_all.py --full                # E7 at the full 100M budget
  python3 run_all.py --experiments base_ce  # CE-only baseline
  python3 run_all.py --experiments phase1b_vicreg,phase1c_mlp_predictor
"""

import argparse
import glob
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
# Default experiment. E3 (predictor asymmetry) is available via
#   python3 run_all.py --experiments phase1c_mlp_predictor
DEFAULT_PLAN = ["phase2_inputaug"]

# Verdict thresholds, calibrated on E1 (healthy at init ~1.0; E1 hit 0.19 by
# step 21 and 0.006 by step 421).
STD_OK, STD_BAD = 0.30, 0.05
STEP_FIXED = 1e-3


def run(cmd, **kw):
    print(f"\n$ {' '.join(cmd)}\n", flush=True)
    return subprocess.run(cmd, cwd=REPO, **kw).returncode


def data_complete(path):
    """A usable dataset needs meta.json + a val shard + >=1 train shard, and
    the token counts in meta must match what was actually written. Guards
    against reusing a half-written directory from a crashed prep run."""
    meta_p = os.path.join(path, "meta.json")
    if not (os.path.exists(meta_p) and glob.glob(os.path.join(path, "val_*.bin"))
            and glob.glob(os.path.join(path, "train_*.bin"))):
        return False
    try:
        meta = json.load(open(meta_p))
    except (json.JSONDecodeError, OSError):
        return False
    on_disk = lambda pat: sum(os.path.getsize(f) for f in
                              glob.glob(os.path.join(path, pat))) // 2  # uint16
    for pat, key in (("val_*.bin", "val_tokens"), ("train_*.bin", "train_tokens")):
        if key not in meta or on_disk(pat) != meta[key]:
            print(f"[data] incomplete: {pat} has {on_disk(pat):,} tokens, "
                  f"meta says {meta.get(key)}", flush=True)
            return False
    return True


def resolve_data(data_dir):
    """Attached Kaggle dataset > already-prepared local shards > prepare now."""
    for p in sorted(glob.glob("/kaggle/input/*")):
        if data_complete(p):
            print(f"[data] using attached Kaggle dataset: {p}", flush=True)
            return p
    if data_complete(data_dir):
        print(f"[data] reusing prepared shards: {data_dir}", flush=True)
        return data_dir
    print(f"[data] preparing FineWeb into {data_dir} (first run; slow)", flush=True)
    tok = os.path.join(data_dir, "tokenizer.json")
    if not os.path.exists(tok):
        run([sys.executable, "train_tokenizer.py", "--out", tok])
        if not os.path.exists(tok):
            sys.exit("tokenizer training failed: no tokenizer.json produced")
    run([sys.executable, "prepare_data.py", "--tokenizer", tok,
         "--out-dir", data_dir])
    # Verify by artifact, not exit code: HF streaming can crash at teardown
    # after the data is fully written.
    if not data_complete(data_dir):
        sys.exit("data preparation failed: artifacts missing or incomplete")
    print("\n[data] TIP: save this notebook version, then add its output as a "
          "Kaggle Dataset and attach it next time to skip tokenization "
          "(and pin the split across experiments).", flush=True)
    return data_dir


def verdict(out_dir, tail=10):
    """Read log.jsonl and judge collapse from the last training records."""
    path = os.path.join(out_dir, "log.jsonl")
    if not os.path.exists(path):
        return None
    recs, vals = [], []
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            (vals if "val_ce" in r else recs).append(r)
    recs = [r for r in recs if "diag_std_ratio" in r][-tail:]
    if not recs:
        return None
    mean = lambda k: sum(r.get(k, float("nan")) for r in recs) / len(recs)
    std, step, cons = mean("diag_std_ratio"), mean("diag_rel_step"), mean("consist")
    if std < STD_BAD:
        state = "COLLAPSED"
    elif std < STD_OK:
        state = "DEGRADED"
    elif step < STEP_FIXED:
        state = "FIXED POINT"
    else:
        state = "HEALTHY"
    return {"state": state, "std_ratio": std, "rel_step": step,
            "consist": cons, "steps": recs[-1]["step"],
            "tokens": recs[-1]["tokens"],
            "val": vals[-1] if vals else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default=",".join(DEFAULT_PLAN),
                    help="comma-separated config basenames (configs/<name>.json)")
    ap.add_argument("--max-tokens", type=int, default=10_000_000,
                    help="token budget per experiment (probe default)")
    ap.add_argument("--full", action="store_true",
                    help="ignore --max-tokens; use each config's own budget")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--k-max", type=int, default=24)
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--probe-depths", default="1,2,4,8,16",
                    help="depths for the frozen-feature linear probe")
    ap.add_argument("--probe-tokens", type=int, default=10_000_000,
                    help="linear-probe training tokens (0 disables)")
    args = ap.parse_args()

    work = args.work_dir or ("/kaggle/working" if os.path.isdir("/kaggle/working")
                             else REPO)
    data_dir = args.data_dir or os.path.join(REPO, "data")
    os.makedirs(data_dir, exist_ok=True)

    if not args.skip_smoke:
        if run([sys.executable, "tests/smoke.py"]):
            sys.exit("smoke test failed - not spending GPU time")

    data = resolve_data(data_dir)
    meta_path = os.path.join(data, "meta.json")
    if os.path.exists(meta_path):
        print("[data] " + json.dumps(json.load(open(meta_path))), flush=True)

    names = [n.strip() for n in args.experiments.split(",") if n.strip()]
    results = {}
    for name in names:
        cfg = os.path.join(REPO, "configs", f"{name}.json")
        if not os.path.exists(cfg):
            print(f"!! no such config: {cfg} - skipping", flush=True)
            continue
        out_dir = os.path.join(work, "out", name)
        os.makedirs(out_dir, exist_ok=True)
        cmd = [sys.executable, "train.py", "--config", cfg,
               "--data-dir", data, "--out-dir", out_dir]
        if not args.full:
            cmd += ["--max-tokens", str(args.max_tokens)]
        latest = os.path.join(out_dir, "latest.pt")
        if os.path.exists(latest):
            cmd += ["--resume", latest]
        if run(cmd):
            print(f"!! training failed for {name}; continuing", flush=True)
            results[name] = None
            continue

        ckpt = os.path.join(out_dir, "best.pt")
        if not os.path.exists(ckpt):
            ckpt = latest
        if os.path.exists(ckpt):
            run([sys.executable, "eval.py", "--ckpt", ckpt, "--data-dir", data,
                 "--k-max", str(args.k_max)])
            tok = os.path.join(out_dir, "tokenizer.json")
            if os.path.exists(tok):
                run([sys.executable, "probe.py", "--ckpt", ckpt,
                     "--tokenizer", tok, "--k-max", str(args.k_max)])
            if args.probe_tokens > 0:
                run([sys.executable, "probe_lm.py", "--ckpt", ckpt,
                     "--data-dir", data, "--depths", args.probe_depths,
                     "--tokens", str(args.probe_tokens)])
        results[name] = verdict(out_dir)

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    for name, v in results.items():
        if v is None:
            print(f"{name:28s} (no result)")
            continue
        print(f"{name:28s} {v['state']:12s} std_ratio={v['std_ratio']:.4f} "
              f"rel_step={v['rel_step']:.5f} branch_cos={-v['consist']:.5f} "
              f"@ step {v['steps']} ({v['tokens']:,} tok)")
        if v["val"]:
            print(f"{'':28s} val_ppl={v['val'].get('val_ppl', float('nan')):.1f} "
                  f"val_obj={v['val'].get('val_obj', float('nan')):+.4f}")
    print("=" * 72)
    print("std_ratio:  >=0.30 healthy | 0.05-0.30 degraded | <0.05 collapsed")
    print("branch_cos: cosine between the two dropout branches; ~1.0 means "
          "they are identical, i.e. collapse (E1 1.000, E4 0.9997, E2 0.849)")
    print(f"artifacts under {os.path.join(work, 'out')}", flush=True)


if __name__ == "__main__":
    main()
