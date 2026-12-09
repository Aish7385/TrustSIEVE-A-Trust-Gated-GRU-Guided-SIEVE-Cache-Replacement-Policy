"""Causal prediction tables: preds[w] = GRU forecast for window w+1 made after window w.

Stored as uint8 (logit range clipped) so 400 windows x 900k objects x 3 heads fits in RAM/disk.
"""
from __future__ import annotations
import json, os
import numpy as np
from .data import WindowedTrace
from . import model as M

RANGES = [(-0.5, 3.5), (-10.0, 6.0), (-10.0, 6.0)]   # per head (lo, hi) for uint8 quantisation


def quantise(p: np.ndarray, head: int) -> np.ndarray:
    lo, hi = RANGES[head]
    return np.clip(np.rint((p - lo) / (hi - lo) * 255.0), 0, 255).astype(np.uint8)


class PredTable:
    def __init__(self, data: np.ndarray, n_seen: np.ndarray, heads=(0, 1, 2)):
        self.data = data                       # uint8 [len(heads), total]
        self.heads = tuple(int(h) for h in heads)
        self.rows = {h: i for i, h in enumerate(self.heads)}
        self.n_seen = np.asarray(n_seen)
        self.off = np.concatenate([[0], np.cumsum(self.n_seen)])

    def window(self, w: int, head: int) -> np.ndarray:
        return self.data[self.rows[head], self.off[w]:self.off[w + 1]]

    @staticmethod
    def build(wt: WindowedTrace, gru: M.NumpyGRU, log=None, heads=(0, 1, 2)) -> "PredTable":
        total = int(wt.n_seen.sum())
        data = np.zeros((len(heads), total), np.uint8)
        h = np.zeros((wt.n_obj, gru.H), np.float32)
        cum = np.zeros(wt.n_obj, np.float32)
        last = np.full(wt.n_obj, -10**6, np.int32)
        pos = 0
        for w in range(wt.n_win):
            x, _ = wt.features(w, cum, last)
            n = x.shape[0]
            h[:n] = gru.step(h[:n], x)
            out = gru.head(h[:n])
            for i, k in enumerate(heads):
                data[i, pos:pos + n] = quantise(out[:, k], k)
            pos += n
            if log and w % 50 == 0:
                log(f"  table window {w}/{wt.n_win}")
        return PredTable(data, wt.n_seen, heads)

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        np.save(os.path.join(path, "pred_u8.npy"), self.data)
        np.save(os.path.join(path, "n_seen.npy"), self.n_seen)
        np.save(os.path.join(path, "heads.npy"), np.array(self.heads))

    @staticmethod
    def load(path: str) -> "PredTable":
        hp = os.path.join(path, "heads.npy")
        return PredTable(np.load(os.path.join(path, "pred_u8.npy"), mmap_mode="r"),
                         np.load(os.path.join(path, "n_seen.npy")),
                         tuple(np.load(hp)) if os.path.exists(hp) else (0, 1, 2))


def heuristic_table(wt: WindowedTrace, kind: str = "cum") -> PredTable:
    """A no-learning stand-in for the GRU, in the same table format (head 2 is the one the cache reads).

    kind='cum'  : log of the cumulative request count         (plain frequency)
    kind='ewma' : log of an exponentially decayed count, 0.95/window (frequency with forgetting)
    Used for the ablation 'does the GRU add anything over a simple count?'.
    """
    total = int(wt.n_seen.sum())
    data = np.zeros((1, total), np.uint8)
    cum = np.zeros(wt.n_obj, np.float32)
    ew = np.zeros(wt.n_obj, np.float32)
    last = np.full(wt.n_obj, -10**6, np.int32)
    pos = 0
    for w in range(wt.n_win):
        _, cnt = wt.features(w, cum, last)
        n = len(cnt)
        ew[:n] = 0.95 * ew[:n] + cnt
        x = np.log1p(cum[:n]) if kind == "cum" else np.log1p(ew[:n])
        data[0, pos:pos + n] = np.clip(np.rint(x / np.log1p(5000.0) * 255.0), 0, 255).astype(np.uint8)
        pos += n
    return PredTable(data, wt.n_seen, heads=(2,))
