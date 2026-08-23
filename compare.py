#!/usr/bin/env python
"""Learning-speed comparison across stack runs.

The question is "does looping one layer make the network learn faster", and
'faster' has four different meanings that must all be reported, because a
looped run buys its extra compute somewhere:

  per TOKEN       -- the task's hard constraint is 100M tokens, so this is
                     the headline: does K>1 reach a given CE on less data?
  per STEP        -- same thing modulo batch size; kept because it is what
                     'optimisation speed' usually means
  per FLOP        -- the honest compute-matched comparison (CLAUDE.md 5)
  per WALL-CLOCK  -- what it actually costs on the rented GPU

A run wins only where it wins; the table makes disagreement between the four
visible instead of letting one of them stand in for the others.
"""

import argparse
import glob
import json
import os

DEFAULT_THRESHOLDS = "7.0,6.5,6.0,5.75,5.5,5.25,5.0"


def load_run(out_dir):
    """-> {name, config, vals:[...], trains:[...]}; vals sorted by step."""
    log = os.path.join(out_dir, "log.jsonl")
    if not os.path.exists(log):
        return None
    vals, trains = [], []
    with open(log) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            (vals if "val_ce" in r else trains).append(r)
    if not vals:
        return None
    vals.sort(key=lambda r: r["step"])
    # a resumed run can repeat steps; keep the last record per step
    dedup = {r["step"]: r for r in vals}
    vals = [dedup[s] for s in sorted(dedup)]
    # A compression run inherits its teacher's data and compute. Charging it
    # only for its own phase would make it look free; fall back to the plain
    # counters for runs that inherited nothing.
    for v in vals:
        v.setdefault("tokens_total", v.get("tokens"))
        v.setdefault("flops_total", v.get("flops"))
    cfg_p = os.path.join(out_dir, "config.json")
    cfg = json.load(open(cfg_p)) if os.path.exists(cfg_p) else {}
    ev_p = os.path.join(out_dir, "eval_results.json")
    ev = json.load(open(ev_p)) if os.path.exists(ev_p) else None
    return {"name": os.path.basename(out_dir.rstrip("/")), "config": cfg,
            "vals": vals, "trains": trains, "eval": ev}


def reach(vals, target, xkey):
    """First x at which val_ce crosses below `target`, linearly interpolated
    between the bracketing evals. None if the run never gets there."""
    prev = None
    for r in vals:
        ce, x = r["val_ce"], r.get(xkey)
        if x is None:
            continue
        if ce <= target:
            if prev is None:
                return float(x)
            ce0, x0 = prev
            if ce0 == ce:
                return float(x)
            f = (ce0 - target) / (ce0 - ce)
            return float(x0 + f * (x - x0))
        prev = (ce, x)
    return None


def fmt(v, kind):
    if v is None:
        return "     -"
    if kind == "tokens_total":
        return f"{v / 1e6:6.1f}"
    if kind == "step":
        return f"{v:6.0f}"
    if kind == "flops_total":
        return f"{v / 1e15:6.2f}"
    if kind == "elapsed_s":
        return f"{v / 60:6.1f}"
    return f"{v:6.2f}"


UNITS = {"tokens_total": ("tokens", "M tokens (incl. inherited)"),
         "step": ("step", "steps"),
         "flops_total": ("flops", "PFLOPs (incl. inherited)"),
         "elapsed_s": ("elapsed_s", "minutes")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None,
                    help="comma-separated run names under <work>/out (default: all)")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--thresholds", default=DEFAULT_THRESHOLDS)
    ap.add_argument("--baseline", default=None,
                    help="run to measure speedups against (default: the K=1 run)")
    ap.add_argument("--out", default=None, help="markdown output path")
    ap.add_argument("--plot", action="store_true", help="also write curves.png")
    args = ap.parse_args()

    repo = os.path.dirname(os.path.abspath(__file__))
    work = args.work_dir or ("/kaggle/working" if os.path.isdir("/kaggle/working")
                             else repo)
    root = os.path.join(work, "out")
    if args.runs:
        dirs = [os.path.join(root, n.strip()) for n in args.runs.split(",") if n.strip()]
    else:
        dirs = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))

    runs = [r for r in (load_run(d) for d in dirs) if r]
    runs = [r for r in runs if r["config"].get("arch") == "stack"]
    if not runs:
        print(f"no stack runs with val records under {root}")
        return
    for d in dirs:
        if os.path.basename(d) not in {r["name"] for r in runs}:
            print(f"[skip] {d}: no stack run with val records there")
    thresholds = [float(x) for x in args.thresholds.split(",")]

    # Speedups are quoted against the unlooped run; falling back to whatever
    # sorts first would silently change what every ratio in the table means.
    named = {r["name"]: r for r in runs}

    def from_scratch_k1(r):
        tc = r["config"].get("train", {})
        # a distilled/warm-started run is not a baseline: it begins already
        # trained, so every ratio against it is meaningless
        return (tc.get("K") == 1 and not tc.get("teacher_run")
                and not tc.get("init_from_run"))

    base = (named.get(args.baseline)
            or next((r for r in runs if from_scratch_k1(r)), None)
            or next((r for r in runs if not r["config"].get("train", {}).get("teacher_run")),
                    runs[0]))

    lines = []
    def emit(s=""):
        print(s)
        lines.append(s)

    emit(f"# Learning-speed comparison ({len(runs)} runs)")
    emit()
    emit("| run | K | params | tok/step | FLOPs/token | final val CE | ppl | bpb | best k (eval) |")
    emit("|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        tc = r["config"].get("train", {})
        last = r["vals"][-1]
        tps = tc.get("batch_size", 0) * tc.get("seq_len", 0) * tc.get("grad_accum", 1)
        tr = r["trains"][-1] if r["trains"] else {}
        fpt = tr.get("flops", 0) / max(tr.get("tokens", 1), 1)
        params = (r["eval"] or {}).get("params")
        bestk = (r["eval"] or {}).get("best_k")
        bpb = last.get("val_bpb")
        # K may have changed during the run (anneal / auto_drop): show both
        kcell = str(tc.get("K"))
        if last.get("K") != tc.get("K"):
            kcell += f" -> {last.get('K')}"
        if tc.get("teacher_run"):
            kcell += f" <= {tc['teacher_run']}@{tc.get('teacher_k')}"
        emit(f"| `{r['name']}` | {kcell} | "
             f"{format(params, ',') if params else '-'} | {tps:,} | "
             f"{fpt:,.0f} | {last['val_ce']:.4f} | {last['val_ppl']:.1f} | "
             f"{f'{bpb:.4f}' if bpb is not None else '-'} | "
             f"{bestk if bestk is not None else '-'} |")
    emit()
    emit("*FLOPs/token is the training cost (forward + backward), averaged "
         "over the run.*")
    emit()

    for xkey, (_, unit) in UNITS.items():
        emit(f"## {unit} to reach a validation CE")
        emit()
        emit("| run | " + " | ".join(f"CE {t}" for t in thresholds) + " |")
        emit("|---" * (len(thresholds) + 1) + "|")
        for r in runs:
            cells = []
            for th in thresholds:
                v = reach(r["vals"], th, xkey)
                b = reach(base["vals"], th, xkey)
                s = fmt(v, xkey).strip()
                # a warm-started run is already under the threshold at its
                # first eval; mark it so the number is not read as learning
                if v is not None and r["vals"][0]["val_ce"] <= th:
                    s += "*"
                if v and b and r is not base:
                    s += f" ({b / v:.2f}x)"
                cells.append(s)
            emit(f"| `{r['name']}` | " + " | ".join(cells) + " |")
        emit()
        emit(f"*(x) = speedup over `{base['name']}` at that threshold; "
             f"higher is better. `*` = the run was already below this "
             f"threshold at its first eval (inherited from a teacher), so the "
             f"figure is its total budget, not a learning rate.*")
        emit()

    emit("## Loop redundancy over training")
    emit()
    emit("`gap_1_K` = val CE(k=1) - val CE(k=K): what all the extra loops "
         "still buy.  ")
    emit("`gap_0_1` = val CE(k=0) - val CE(k=1): what the looped block buys "
         "at all (guards the trivial 'loop learned the identity' solution).")
    emit()
    for r in runs:
        tc = r["config"].get("train", {})
        if (tc.get("K") or 1) <= 1:
            continue
        emit(f"### `{r['name']}`")
        emit()
        emit("| tokens (M) | K | val CE | gap_1_K | gap_0_1 | " +
             " | ".join(f"CE(k={k})" for k in (0, 1, 2, 4, 8)) + " |")
        emit("|---" * 10 + "|")
        for v in r["vals"]:
            byk = v.get("val_ce_by_k", {})
            cells = " | ".join(
                (f"{byk[str(k)]:.4f}" if str(k) in byk else "-") for k in (0, 1, 2, 4, 8))
            emit(f"| {v['tokens'] / 1e6:.1f} | {v.get('K')} | {v['val_ce']:.4f} | "
                 f"{v.get('gap_1_K', float('nan')):+.4f} | "
                 f"{v.get('gap_0_1', float('nan')):+.4f} | {cells} |")
        emit()

    out = args.out or os.path.join(root, "compare.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump({r["name"]: {"config": r["config"], "vals": r["vals"],
                               "eval": r["eval"]} for r in runs}, f, indent=2)
    print(f"\nsaved {out}")

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available; skipping plot")
            return
        fig, axes = plt.subplots(1, 4, figsize=(22, 4.5))
        for ax, (xkey, (_, unit)) in zip(axes, UNITS.items()):
            for r in runs:
                xs = [v.get(xkey) for v in r["vals"]]
                ys = [v["val_ce"] for v in r["vals"]]
                pts = [(x, y) for x, y in zip(xs, ys) if x is not None]
                if not pts:
                    continue
                scale = {"tokens_total": 1e6, "flops_total": 1e15,
                         "elapsed_s": 60, "step": 1}[xkey]
                # matplotlib hides legend labels that start with "_"
                ax.plot([p[0] / scale for p in pts], [p[1] for p in pts],
                        marker="o", ms=3, label=r["name"].lstrip("_") or r["name"])
            ax.set_xlabel(unit)
            ax.set_ylabel("val CE (nats)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle("SimLoop-Stack: learning speed vs tokens / steps / FLOPs / wall-clock")
        fig.tight_layout()
        p = os.path.join(root, "curves.png")
        fig.savefig(p, dpi=130)
        print(f"saved {p}")


if __name__ == "__main__":
    main()
