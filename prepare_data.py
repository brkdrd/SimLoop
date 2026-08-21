#!/usr/bin/env python
"""Tokenize FineWeb into uint16 shards.

Split protocol (leakage rule, same deterministic stream everywhere):
  docs [0, val_docs)         -> val_000.bin  (+ byte count for bpb)
  docs [val_docs, ...)       -> train_XXX.bin until --train-tokens
Documents are joined with the <|endoftext|> token. Default prepares 105M
train tokens on disk; the TRAINER enforces the 100M-token budget.
"""

import argparse
import json
import os

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

EOT = "<|endoftext|>"


def flush(buf, path):
    arr = np.array(buf, dtype=np.uint16)
    arr.tofile(path)
    print(f"wrote {path}: {len(arr):,} tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--val-docs", type=int, default=2000)
    ap.add_argument("--train-tokens", type=int, default=105_000_000)
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    ap.add_argument("--batch-docs", type=int, default=256)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    eot = tok.token_to_id(EOT)
    assert eot is not None
    assert tok.get_vocab_size() <= 65536, "uint16 overflow"
    os.makedirs(args.out_dir, exist_ok=True)

    ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT",
                      split="train", streaming=True)
    it = iter(ds)

    # --- val: first val_docs documents, held out before anything else ---
    val_ids, val_bytes = [], 0
    batch = []
    for _ in range(args.val_docs):
        text = next(it)["text"]
        val_bytes += len(text.encode("utf-8"))
        batch.append(text)
        if len(batch) == args.batch_docs:
            for enc in tok.encode_batch(batch):
                val_ids.extend(enc.ids)
                val_ids.append(eot)
            batch = []
    for enc in tok.encode_batch(batch) if batch else []:
        val_ids.extend(enc.ids)
        val_ids.append(eot)
    flush(val_ids, os.path.join(args.out_dir, "val_000.bin"))

    meta = {"val_tokens": len(val_ids), "val_bytes": val_bytes,
            "val_docs": args.val_docs, "vocab_size": tok.get_vocab_size(),
            "eot_id": eot, "dataset": "HuggingFaceFW/fineweb:sample-10BT"}

    # --- train: subsequent documents until train_tokens ---
    buf, shard_i, total = [], 0, 0
    batch = []

    def encode_batch(b):
        nonlocal buf, shard_i, total
        for enc in tok.encode_batch(b):
            buf.extend(enc.ids)
            buf.append(eot)
        total_now = total + len(buf)
        if len(buf) >= args.shard_tokens:
            flush(buf[:args.shard_tokens],
                  os.path.join(args.out_dir, f"train_{shard_i:03d}.bin"))
            rest = buf[args.shard_tokens:]
            total += args.shard_tokens
            shard_i += 1
            buf = rest
        return total_now

    for doc in it:
        batch.append(doc["text"])
        if len(batch) == args.batch_docs:
            if encode_batch(batch) >= args.train_tokens:
                batch = []
                break
            batch = []
    if batch:
        encode_batch(batch)
    if buf:
        keep = min(len(buf), args.train_tokens - total)
        if keep > 0:
            flush(buf[:keep], os.path.join(args.out_dir, f"train_{shard_i:03d}.bin"))
            total += keep

    meta["train_tokens"] = total
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: val {meta['val_tokens']:,} tokens / {val_bytes:,} bytes | "
          f"train {total:,} tokens")


if __name__ == "__main__":
    main()
