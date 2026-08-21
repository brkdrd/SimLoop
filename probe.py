#!/usr/bin/env python
"""Abstraction probe: do within-category nouns (chair/table) converge across
loops faster than cross-category ones (chair/dog)?

Fix applied: states are CONTEXTUAL per-token states, so the probe swaps the
noun inside the same carrier sentence and reads the post-norm state at the
noun's last subtoken (templates end with the noun; under causal attention the
suffix would be invisible there anyway). Reported per k: mean pairwise cosine
within category vs across categories, averaged over templates.
"""

import argparse
import json
import os

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from simloop.model import SimLoop, SimLoopConfig

CATEGORIES = {
    "furniture": ["chair", "table", "sofa", "bed", "desk", "bench"],
    "animal": ["dog", "cat", "horse", "cow", "sheep", "rabbit"],
    "vehicle": ["car", "truck", "bus", "train", "bicycle", "boat"],
    "fruit": ["apple", "banana", "orange", "pear", "grape", "lemon"],
}

TEMPLATES = [
    "Yesterday I finally bought a new {}",
    "In the corner of the yard there was a small {}",
    "She spent the whole morning looking at the {}",
    "The old photograph showed a very large {}",
    "Nobody expected to find such an unusual {}",
]


@torch.no_grad()
def noun_states(model, tok, text, k_max, device):
    """Post-norm state at the last token, for k = 0..k_max."""
    ids = torch.tensor([tok.encode(text).ids], device=device)
    z = model.embed(ids)
    out = [model.post(z)[0, -1].float()]
    for _ in range(k_max):
        z = model.step(z)
        out.append(model.post(z)[0, -1].float())
    return out  # list of [d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=None,
                    help="default: tokenizer.json next to the checkpoint")
    ap.add_argument("--k-max", type=int, default=24)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = SimLoop(SimLoopConfig(**ck["model_cfg"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok_path = args.tokenizer or os.path.join(
        os.path.dirname(args.ckpt) or ".", "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)

    # states[template][word] = list over k of [d]
    states = {}
    for ti, tmpl in enumerate(TEMPLATES):
        states[ti] = {}
        for cat, words in CATEGORIES.items():
            for w in words:
                states[ti][w] = noun_states(model, tok, tmpl.format(w),
                                            args.k_max, device)

    word_cat = {w: c for c, ws in CATEGORIES.items() for w in ws}
    words = list(word_cat)
    within, across = [[] for _ in range(args.k_max + 1)], [[] for _ in range(args.k_max + 1)]
    for ti in states:
        for i, w1 in enumerate(words):
            for w2 in words[i + 1:]:
                for k in range(args.k_max + 1):
                    c = F.cosine_similarity(states[ti][w1][k],
                                            states[ti][w2][k], dim=0).item()
                    (within if word_cat[w1] == word_cat[w2] else across)[k].append(c)

    rows = []
    print(f"{'k':>3} {'within_cat':>11} {'across_cat':>11} {'gap':>8}")
    for k in range(args.k_max + 1):
        wi = sum(within[k]) / len(within[k])
        ac = sum(across[k]) / len(across[k])
        rows.append({"k": k, "within": wi, "across": ac, "gap": wi - ac})
        print(f"{k:>3} {wi:>11.4f} {ac:>11.4f} {wi - ac:>8.4f}")

    out = args.out or os.path.join(os.path.dirname(args.ckpt) or ".", "probe_results.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
