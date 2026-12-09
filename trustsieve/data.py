"""Trace loading + per-window count structures for the GRU popularity model.

Everything here is causal by construction: window w's counts are only ever
used after window w has ended.
"""
from __future__ import annotations
import numpy as np

REC = np.dtype([("t", "<u4"), ("id", "<u8"), ("size", "<u4"), ("next", "<i8")])


class WindowedTrace:
    """A trace re-indexed for the GRU.

    Objects are renumbered by *first appearance*, so "objects seen up to window
    w" is always the contiguous slice [0, n_seen[w]).  That makes the dense
    per-window GRU update a plain slice operation.
    """

    def __init__(self, path: str, window: int = 25_000, max_requests: int | None = None):
        rec = np.fromfile(path, dtype=REC, count=-1 if max_requests is None else max_requests)
        rec = rec[rec["size"] > 0]
        self.raw_id = rec["id"]
        uniq, first_idx, inv = np.unique(rec["id"], return_index=True, return_inverse=True)
        order = np.argsort(first_idx, kind="stable")
        rank = np.empty(len(uniq), dtype=np.int32)
        rank[order] = np.arange(len(uniq), dtype=np.int32)
        self.oid = rank[inv].astype(np.int32)          # compact id per request
        self.n_obj = len(uniq)
        sz = np.zeros(self.n_obj, dtype=np.float32)
        sz[self.oid[::-1]] = rec["size"][::-1]          # first-seen size wins
        self.size = sz
        self.req_size = rec["size"].astype(np.int64)
        self.n_req = len(self.oid)
        self.window = int(window)
        self.n_win = (self.n_req + window - 1) // window
        self.first_win = np.full(self.n_obj, -1, dtype=np.int32)
        ids, cnts, n_seen = [], [], []
        seen = 0
        for w in range(self.n_win):
            a, b = w * window, min((w + 1) * window, self.n_req)
            u, c = np.unique(self.oid[a:b], return_counts=True)
            ids.append(u.astype(np.int32)); cnts.append(c.astype(np.float32))
            new = u[u >= seen]
            self.first_win[new] = w
            seen = max(seen, int(u.max()) + 1)
            n_seen.append(seen)
        self.win_ids, self.win_cnt, self.n_seen = ids, cnts, np.array(n_seen)
        self.log_size = (np.log(self.size) / 8.0).astype(np.float32)   # ~0..1
        self.count_only = False     # True -> only the per-window request count is visible (PA-Cache baseline)

    # ---- dense per-window GRU inputs --------------------------------------
    N_FEAT = 6

    def features(self, w: int, cum: np.ndarray, last: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Inputs x_w for all objects seen by the end of window w.

        cum  : cumulative request count through window w   (updated in place)
        last : window index of the most recent request     (updated in place)
        Returns (x [n,6], cnt [n]).
        """
        n = int(self.n_seen[w])
        cnt = np.zeros(n, dtype=np.float32)
        cnt[self.win_ids[w]] = self.win_cnt[w]
        cum[:n] += cnt
        last[:n][cnt > 0] = w
        age = (w - self.first_win[:n]).astype(np.float32)
        idle = (w - last[:n]).astype(np.float32)
        x = np.empty((n, self.N_FEAT), dtype=np.float32)
        x[:, 0] = np.log1p(cnt)
        x[:, 1] = np.log1p(cum[:n]) / 3.0
        x[:, 2] = self.log_size[:n]
        x[:, 3] = np.log1p(age) / 3.0
        x[:, 4] = np.log1p(cum[:n] / (age + 1.0))        # mean requests per window
        x[:, 5] = np.log1p(idle) / 3.0                    # windows since last request
        if self.count_only:
            x[:, 1:] = 0.0
        return x, cnt

    def next_counts(self, w: int, n: int) -> np.ndarray:
        """Count of each of the first n objects in window w+1 (target)."""
        out = np.zeros(n, dtype=np.float32)
        ids, c = self.win_ids[w + 1], self.win_cnt[w + 1]
        m = ids < n
        out[ids[m]] = c[m]
        return out

    def reuse_within(self, w: int, n: int, horizon: int) -> np.ndarray:
        """1 if the object is requested at least once in windows w+1..w+horizon."""
        out = np.zeros(n, dtype=np.float32)
        for k in range(1, horizon + 1):
            if w + k >= self.n_win:
                break
            ids = self.win_ids[w + k]
            out[ids[ids < n]] = 1.0
        return out

    def summary(self) -> dict:
        once = int((np.bincount(self.oid, minlength=self.n_obj) == 1).sum())
        return dict(requests=self.n_req, objects=self.n_obj, windows=self.n_win,
                    window=self.window, once_frac=once / self.n_obj,
                    footprint_bytes=int(self.size.sum()))
