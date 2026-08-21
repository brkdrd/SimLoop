#!/usr/bin/env python
"""Train a byte-level BPE (vocab 16384) on FineWeb text.

Leakage rule: the first --val-docs documents of the (deterministic) stream are
the val holdout — this script SKIPS them and trains the tokenizer on the next
--train-docs documents, which belong to the train side.

RAM note: sized for Kaggle's ~13GB kernel — 100k docs truncated to 20k chars
(~230MB corpus) is ample for a 16k-vocab BPE.
"""

import argparse
import os
import sys

from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--val-docs", type=int, default=2000)
    ap.add_argument("--train-docs", type=int, default=100_000)
    ap.add_argument("--max-doc-chars", type=int, default=20_000,
                    help="truncate docs for tokenizer training only (RAM cap)")
    ap.add_argument("--out", default="data/tokenizer.json")
    args = ap.parse_args()

    ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT",
                      split="train", streaming=True)

    def texts():
        it = iter(ds)
        for _ in range(args.val_docs):  # skip val holdout
            next(it)
        for i, doc in enumerate(it):
            if i >= args.train_docs:
                return
            yield doc["text"][:args.max_doc_chars]

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True)
    tok.train_from_iterator(texts(), trainer)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tok.save(args.out)
    print(f"saved {args.out} | vocab {tok.get_vocab_size()} | "
          f"eot id {tok.token_to_id(EOT)}")

    # HF datasets' streaming stack leaves background threads that crash during
    # interpreter finalization (PyGILState_Release). Everything is written and
    # flushed above, so bypass finalization rather than exit non-zero.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
