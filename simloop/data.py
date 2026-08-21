"""Token shard access. Shards are flat uint16 .bin files written by
prepare_data.py; val is a single shard held out from the head of the FineWeb
stream before anything else touches it (no leakage)."""

import glob
import os

import numpy as np
import torch


class TokenBins:
    def __init__(self, arrs):
        assert arrs, "no shards"
        self.arrs = arrs
        self.sizes = np.array([len(a) for a in arrs], dtype=np.float64)
        self.probs = self.sizes / self.sizes.sum()

    @classmethod
    def from_dir(cls, data_dir, split):
        paths = sorted(glob.glob(os.path.join(data_dir, f"{split}_*.bin")))
        if not paths:
            raise FileNotFoundError(f"no {split}_*.bin in {data_dir}")
        return cls([np.memmap(p, dtype=np.uint16, mode="r") for p in paths])

    @classmethod
    def from_arrays(cls, arrays):  # for tests
        return cls([np.asarray(a, dtype=np.uint16) for a in arrays])

    @property
    def total_tokens(self):
        return int(self.sizes.sum())

    def sample(self, rng, batch_size, seq_len):
        """Random contiguous windows. Returns x, y = [B, T] int64 (y shifted by 1)."""
        xs = np.empty((batch_size, seq_len + 1), dtype=np.int64)
        for i in range(batch_size):
            a = self.arrs[rng.choice(len(self.arrs), p=self.probs)]
            off = int(rng.integers(0, len(a) - seq_len - 1))
            xs[i] = a[off:off + seq_len + 1].astype(np.int64)
        t = torch.from_numpy(xs)
        return t[:, :-1], t[:, 1:]

    def sequential_batches(self, batch_size, seq_len, max_batches=None):
        """Deterministic tiling for eval: stride seq_len, window seq_len+1, so
        every token (except the first per shard and a <seq_len tail) is a
        prediction target exactly once."""
        buf, count = [], 0
        for a in self.arrs:
            n_win = (len(a) - 1) // seq_len
            for w in range(n_win):
                s = w * seq_len
                win = a[s:s + seq_len + 1]
                if len(win) < seq_len + 1:
                    break
                buf.append(torch.from_numpy(win.astype(np.int64)))
                if len(buf) == batch_size:
                    xb = torch.stack(buf)
                    buf = []
                    yield xb[:, :-1], xb[:, 1:]
                    count += 1
                    if max_batches is not None and count >= max_batches:
                        return
        if buf and max_batches is None:
            xb = torch.stack(buf)
            yield xb[:, :-1], xb[:, 1:]
