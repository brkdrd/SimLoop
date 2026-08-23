#!/usr/bin/env python
"""One-command driver: data -> train -> eval -> verdict, for one or more
experiments. This is the file the Kaggle notebook calls, so all pipeline
logic lives here (in the repo, updated by git pull) rather than in notebook
cells, which go stale once pasted into Kaggle's editor.

  python3 run_all.py                        # E9 sweep (30M-token probes)
  python3 run_all.py --full                 # the same sweep at 100M tokens
  python3 run_all.py --experiments stack_k4_distill,stack_k4_autodrop
  python3 run_all.py --experiments phase2_inputaug   # the suspended SSL line
"""

import argparse
import glob
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
# Default plan: E9, "is a looped layer a training accelerator?". The four
# runs are the same network with the same init and the same data order; K is
# the only difference between them, which is what makes the learning-curve
# comparison mean anything.
DEFAULT_PLAN = ["stack_k1", "stack_k2", "stack_k4", "stack_k8"]

# The phase-1/2 SSL configs (E1-E8) still run:
#   python3 run_all.py --experiments phase2_inputaug
#
# E10 compresses a saturated looped model into a shallow one. The compression
# configs read `stack_k4` as a frozen teacher, so it must have been trained
# first (in this session or a previous one, under the same work dir):
#   python3 run_all.py --experiments stack_compress_k1,stack_compress_k2,stack_k1_60m

# Verdict thresholds, calibrated on E1 (healthy at init ~1.0; E1 hit 0.19 by
# step 21 and 0.006 by step 421).
STD_OK, STD_BAD = 0.30, 0.05
STEP_FIXED = 1e-3


def train_cfg_of(cfg_path):
    try:
        with open(cfg_path) as f:
            return json.load(f).get("train", {})
    except (OSError, json.JSONDecodeError):
        return {}


def arch_of(cfg_path):
    """Which trainer a config belongs to. Missing key = the original SSL
    architecture, so every phase-1/2 config keeps working untouched."""
    try:
        with open(cfg_path) as f:
            return json.load(f).get("arch", "simloop")
    except (OSError, json.JSONDecodeError):
        return "simloop"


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
    # A dataset built from a saved version's output holds the whole working
    # directory, so the shards sit a level or two down (<ds>/SimLoop/data),
    # not at the dataset root.
    for depth in ("*", "*/*", "*/*/*"):
        for p in sorted(glob.glob(os.path.join("/kaggle/input", depth))):
            if os.path.isdir(p) and data_complete(p):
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


def stack_verdict(out_dir):
    """Read log.jsonl for a stack run: final val CE and whether the extra
    loops are still buying anything."""
    path = os.path.join(out_dir, "log.jsonl")
    if not os.path.exists(path):
        return None
    vals = []
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "val_ce" in r:
                vals.append(r)
    if not vals:
        return None
    last = max(vals, key=lambda r: r["step"])
    ev_p = os.path.join(out_dir, "eval_results.json")
    ev = json.load(open(ev_p)) if os.path.exists(ev_p) else {}
    return {"arch": "stack", "K": last.get("K"), "val_ce": last["val_ce"],
            "val_ppl": last["val_ppl"], "val_bpb": last.get("val_bpb"),
            "gap_1_K": last.get("gap_1_K"), "gap_0_1": last.get("gap_0_1"),
            "steps": last["step"], "tokens": last["tokens"],
            "elapsed_s": last.get("elapsed_s"), "flops": last.get("flops"),
            "state": ev.get("verdict", "").split(":")[0] or "-"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default=",".join(DEFAULT_PLAN),
                    help="comma-separated config basenames (configs/<name>.json)")
    ap.add_argument("--max-tokens", type=int, default=30_000_000,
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
        for suite in ("tests/smoke.py", "tests/smoke_stack.py"):
            if run([sys.executable, suite]):
                sys.exit(f"{suite} failed - not spending GPU time")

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
        arch = arch_of(cfg)
        trainer = "train_stack.py" if arch == "stack" else "train.py"
        evaler = "eval_stack.py" if arch == "stack" else "eval.py"
        out_dir = os.path.join(work, "out", name)
        os.makedirs(out_dir, exist_ok=True)
        cmd = [sys.executable, trainer, "--config", cfg,
               "--data-dir", data, "--out-dir", out_dir]
        # budget_locked configs (e.g. the 60M-token control that has to match
        # a compression run's inherited + own budget) keep their own budget;
        # overriding it would silently turn the control into a duplicate.
        if not args.full and not train_cfg_of(cfg).get("budget_locked"):
            cmd += ["--max-tokens", str(args.max_tokens)]
        elif not args.full:
            print(f"[{name}] budget_locked: using the config's own "
                  f"{train_cfg_of(cfg).get('max_tokens'):,} tokens, "
                  f"not --max-tokens", flush=True)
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
        k_max = min(args.k_max, 12) if arch == "stack" else args.k_max
        if os.path.exists(ckpt):
            run([sys.executable, evaler, "--ckpt", ckpt, "--data-dir", data,
                 "--k-max", str(k_max)])
            # the SSL probes read phase-1 representations; a CE-trained stack
            # is judged by perplexity, so they are skipped for arch=stack
            if arch != "stack":
                tok = os.path.join(out_dir, "tokenizer.json")
                if os.path.exists(tok):
                    run([sys.executable, "probe.py", "--ckpt", ckpt,
                         "--tokenizer", tok, "--k-max", str(args.k_max)])
                if args.probe_tokens > 0:
                    run([sys.executable, "probe_lm.py", "--ckpt", ckpt,
                         "--data-dir", data, "--depths", args.probe_depths,
                         "--tokens", str(args.probe_tokens)])
        results[name] = stack_verdict(out_dir) if arch == "stack" else verdict(out_dir)

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    any_stack = False
    for name, v in results.items():
        if v is None:
            print(f"{name:28s} (no result)")
            continue
        if v.get("arch") == "stack":
            any_stack = True
            mins = (v["elapsed_s"] or 0) / 60
            print(f"{name:28s} K={v['K']:<2} val_ce={v['val_ce']:.4f} "
                  f"ppl={v['val_ppl']:8.2f} "
                  f"bpb={(v['val_bpb'] if v['val_bpb'] is not None else float('nan')):.4f} "
                  f"@ {v['tokens'] / 1e6:.0f}M tok / {v['flops'] or 0:.2e} FLOPs "
                  f"/ {mins:.0f} min")
            print(f"{'':28s} gap CE(k=1)-CE(k=K)={v['gap_1_K']:+.4f}  "
                  f"CE(k=0)-CE(k=1)={v['gap_0_1']:+.4f}  {v['state']}")
            continue
        print(f"{name:28s} {v['state']:12s} std_ratio={v['std_ratio']:.4f} "
              f"rel_step={v['rel_step']:.5f} branch_cos={-v['consist']:.5f} "
              f"@ step {v['steps']} ({v['tokens']:,} tok)")
        if v["val"]:
            print(f"{'':28s} val_ppl={v['val'].get('val_ppl', float('nan')):.1f} "
                  f"val_obj={v['val'].get('val_obj', float('nan')):+.4f}")
    print("=" * 72)
    if any_stack:
        print("gap_1_K > 0: the extra loops still buy CE (NOT redundant yet)")
        print("gap_0_1 ~ 0: the looped block learned nothing - 'redundant' "
              "for the trivial reason")
        run([sys.executable, "compare.py", "--work-dir", work, "--plot"])
        print()
    print("std_ratio:  >=0.30 healthy | 0.05-0.30 degraded | <0.05 collapsed")
    print("branch_cos: cosine between the two dropout branches; ~1.0 means "
          "they are identical, i.e. collapse (E1 1.000, E4 0.9997, E2 0.849)")
    print(f"artifacts under {os.path.join(work, 'out')}", flush=True)


if __name__ == "__main__":
    main()
