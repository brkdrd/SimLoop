#!/usr/bin/env python
"""Tokenize FineWeb into uint16 shards — constant-memory streaming.

Split protocol (leakage rule, same deterministic stream everywhere):
  docs [0, val_docs)         -> val_000.bin  (+ byte count for bpb)
  docs [val_docs, ...)       -> train_XXX.bin until --train-tokens
Documents are joined with the <|endoftext|> token. Default prepares 105M
train tokens on disk; the TRAINER enforces the 100M-token budget.

RAM note: tokens are streamed into one preallocated uint16 shard buffer
(shard_tokens * 2 bytes, 100MB at the default) and flushed to disk when
full — never a Python list of the whole stream. Fits Kaggle's ~13GB kernel.
"""

import argparse
import itertools
import json
import os
import sys

import numpy as np

EOT = "<|endoftext|>"


class ShardWriter:
    """Fills a preallocated uint16 buffer, flushes full shards to disk.
    Holds at most one shard in RAM; optionally hard-caps total tokens."""

    def __init__(self, out_dir, prefix, shard_tokens, max_tokens=None):
        self.out_dir, self.prefix = out_dir, prefix
        self.cap = shard_tokens
        self.max_tokens = max_tokens
        self.buf = np.empty(shard_tokens, dtype=np.uint16)
        self.fill = 0
        self.shard_i = 0
        self.total = 0

    @property
    def done(self):
        return self.max_tokens is not None and self.total >= self.max_tokens

    def add(self, ids):
        arr = np.asarray(ids, dtype=np.uint16)
        if self.max_tokens is not None:
            arr = arr[:max(0, self.max_tokens - self.total)]
        while arr.size:
            take = min(arr.size, self.cap - self.fill)
            self.buf[self.fill:self.fill + take] = arr[:take]
            self.fill += take
            self.total += int(take)
            arr = arr[take:]
            if self.fill == self.cap:
                self._flush()

    def _flush(self):
        if self.fill == 0:
            return
        path = os.path.join(self.out_dir, f"{self.prefix}_{self.shard_i:03d}.bin")
        self.buf[:self.fill].tofile(path)
        print(f"wrote {path}: {self.fill:,} tokens", flush=True)
        self.shard_i += 1
        self.fill = 0

    def close(self):
        self._flush()


def encode_stream(tok, texts, writer, eot, batch_docs, count_bytes=False):
    """Encode texts in batches straight into the writer. Returns utf-8 bytes
    seen (0 unless count_bytes)."""
    nbytes = 0
    batch = []

    def drain():
        for enc in tok.encode_batch(batch):
            writer.add(enc.ids + [eot])
        batch.clear()

    for text in texts:
        if count_bytes:
            nbytes += len(text.encode("utf-8"))
        batch.append(text)
        if len(batch) == batch_docs:
            drain()
            if writer.done:
                return nbytes
    if batch:
        drain()
    return nbytes


def main():
    from datasets import load_dataset  # lazy: not needed for tests
    from tokenizers import Tokenizer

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
    it = (doc["text"] for doc in ds)

    # --- val: first val_docs documents, held out before anything else ---
    val_w = ShardWriter(args.out_dir, "val", args.shard_tokens)
    val_bytes = encode_stream(tok, itertools.islice(it, args.val_docs),
                              val_w, eot, args.batch_docs, count_bytes=True)
    val_w.close()
    assert val_w.shard_i == 1, "val unexpectedly spilled into multiple shards"

    # --- train: subsequent documents until train_tokens ---
    train_w = ShardWriter(args.out_dir, "train", args.shard_tokens,
                          max_tokens=args.train_tokens)
    encode_stream(tok, it, train_w, eot, args.batch_docs)
    train_w.close()

    meta = {"val_tokens": val_w.total, "val_bytes": val_bytes,
            "val_docs": args.val_docs, "vocab_size": tok.get_vocab_size(),
            "eot_id": eot, "train_tokens": train_w.total,
            "dataset": "HuggingFaceFW/fineweb:sample-10BT"}
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: val {val_w.total:,} tokens / {val_bytes:,} bytes | "
          f"train {train_w.total:,} tokens")

    # HF datasets' streaming stack leaves background threads that crash during
    # interpreter finalization (PyGILState_Release). Everything is written and
    # flushed above, so bypass finalization rather than exit non-zero.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
