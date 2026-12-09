"""GRU popularity model: PyTorch for training, NumPy for causal inference.

One GRU cell per object.  Every window the cell is stepped with
x_w = [log1p(count), log1p(cum count), log size, log1p(age)] and the head
predicts popularity in the *next* window(s).  Idle windows are stepped too
(count = 0), so the update gate z learns how much history to keep vs. drop.
"""
from __future__ import annotations
import time
import numpy as np
from .data import WindowedTrace

HORIZONS = (4, 16)          # reuse-within-H-windows auxiliary heads
N_OUT = 1 + len(HORIZONS)    # [log1p next count, reuse@4, reuse@16]


# ----------------------------------------------------------------------------
# training data
# ----------------------------------------------------------------------------
def build_sequences(wt: WindowedTrace, t_train: int, n_obj: int, seed: int = 0, idle_weight: float = 0.15):
    """Left-aligned (by first appearance) training sequences.

    Uses only windows 0..t_train-1; targets for step w come from windows
    <= t_train-1, so nothing after the training cut is touched.
    M is a loss weight: 1 for objects requested in the last 16 windows (the ones a
    cache actually holds), `idle_weight` for long-idle objects, 0 for padding.
    """
    rng = np.random.default_rng(seed)
    n_train_objs = int(wt.n_seen[t_train - 2])      # objects with a step that has a target
    k = min(n_obj, n_train_objs)
    pick = np.sort(rng.choice(n_train_objs, size=k, replace=False))
    L = t_train - 1
    X = np.zeros((k, L, wt.N_FEAT), np.float32)
    Y = np.zeros((k, L, N_OUT), np.float32)
    M = np.zeros((k, L), np.float32)
    cum = np.zeros(wt.n_obj, np.float32)
    last = np.full(wt.n_obj, -10**6, np.int32)
    first = wt.first_win[pick]
    for w in range(t_train - 1):
        x, _ = wt.features(w, cum, last)
        n = x.shape[0]
        sel = first <= w
        ids = pick[sel]
        pos = w - first[sel]
        rows = np.nonzero(sel)[0]
        X[rows, pos] = x[ids]
        nc = wt.next_counts(w, n)[ids]
        Y[rows, pos, 0] = np.log1p(nc)
        for j, h in enumerate(HORIZONS):
            hh = min(h, t_train - 1 - w)               # never look past the training cut
            Y[rows, pos, 1 + j] = wt.reuse_within(w, n, hh)[ids]
        recent = (w - last[ids]) < 16
        M[rows, pos] = np.where(recent, 1.0, idle_weight)
    return X, Y, M


# ----------------------------------------------------------------------------
# PyTorch model (training side)
# ----------------------------------------------------------------------------
def make_torch_model(hidden: int = 16):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(WindowedTrace.N_FEAT, hidden, batch_first=True)
            self.head = nn.Linear(hidden, N_OUT)

        def forward(self, x):
            h, _ = self.gru(x)
            return self.head(h)

    return Net()


def train_gru(X, Y, M, hidden=16, epochs=8, batch=2048, lr=4e-3, device="cpu",
              val_frac=0.1, seed=0, log=print):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    net = make_torch_model(hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    k = X.shape[0]
    perm = np.random.default_rng(seed).permutation(k)
    nv = int(k * val_frac)
    vi, ti = perm[:nv], perm[nv:]
    Xt, Yt, Mt = (torch.from_numpy(a) for a in (X, Y, M))

    def loss_fn(idx):
        x, y, m = Xt[idx].to(device), Yt[idx].to(device), Mt[idx].to(device)
        out = net(x)
        l_cnt = ((out[..., 0] - y[..., 0]) ** 2 * m).sum() / m.sum()
        l_re = sum((F.binary_cross_entropy_with_logits(out[..., 1 + j], y[..., 1 + j], reduction="none") * m).sum() / m.sum()
                   for j in range(len(HORIZONS)))
        return l_cnt + 0.5 * l_re, l_cnt, l_re

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = []
    for ep in range(epochs):
        t0 = time.time(); net.train()
        sh = np.random.default_rng(seed + ep).permutation(ti)
        tot = 0.0; nb = 0
        for i in range(0, len(sh), batch):
            idx = torch.from_numpy(sh[i:i + batch])
            loss, _, _ = loss_fn(idx)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); tot += loss.item(); nb += 1
        sched.step()
        net.eval()
        with torch.no_grad():
            vl, vc, vr = (float(v) for v in loss_fn(torch.from_numpy(vi)))
        hist.append(dict(epoch=ep + 1, train_loss=tot / nb, val_loss=vl, val_count_mse=vc, val_reuse_bce=vr))
        log(f"epoch {ep+1}/{epochs}  train {tot/nb:.4f}  val {vl:.4f} (count mse {vc:.4f}, reuse bce {vr:.4f})  {time.time()-t0:.0f}s")
    return net, hist


def export_weights(net) -> dict:
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    return dict(W_ih=sd["gru.weight_ih_l0"], W_hh=sd["gru.weight_hh_l0"],
                b_ih=sd["gru.bias_ih_l0"], b_hh=sd["gru.bias_hh_l0"],
                W_out=sd["head.weight"], b_out=sd["head.bias"])


# ----------------------------------------------------------------------------
# NumPy inference (identical maths to torch.nn.GRU) + gate readout
# ----------------------------------------------------------------------------
def _sig(a):
    return 1.0 / (1.0 + np.exp(-a))


class NumpyGRU:
    def __init__(self, w: dict):
        self.w = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in w.items()}
        self.H = self.w["W_hh"].shape[1]

    def step(self, h: np.ndarray, x: np.ndarray, want_gates: bool = False):
        """h' = (1-z)*n + z*h with r,z,n as in torch.nn.GRU (gate order r,z,n)."""
        w, H = self.w, self.H
        gi = x @ w["W_ih"].T + w["b_ih"]
        gh = h @ w["W_hh"].T + w["b_hh"]
        r = _sig(gi[:, :H] + gh[:, :H])
        z = _sig(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h2 = (1.0 - z) * n + z * h
        return (h2, z, r) if want_gates else h2

    def head(self, h: np.ndarray) -> np.ndarray:
        return h @ self.w["W_out"].T + self.w["b_out"]


def run_dense(wt: WindowedTrace, gru: NumpyGRU, upto: int | None = None, keep: bool = True,
              collect_gates: bool = False, log=None):
    """Step the GRU over windows 0..upto for every object seen so far.

    Yields/returns per-window head outputs *after* window w (so they are
    forecasts for window w+1 and use only windows <= w).
    Returns (preds, gates): preds[w] is float16 [n_seen[w], N_OUT].
    """
    upto = wt.n_win - 1 if upto is None else upto
    h = np.zeros((wt.n_obj, gru.H), np.float32)
    cum = np.zeros(wt.n_obj, np.float32)
    last = np.full(wt.n_obj, -10**6, np.int32)
    preds, gates = [], []
    t0 = time.time()
    for w in range(upto + 1):
        x, cnt = wt.features(w, cum, last)
        n = x.shape[0]
        if collect_gates:
            h2, z, r = gru.step(h[:n], x, want_gates=True)
            active = cnt > 0
            new = wt.first_win[:n] == w
            gates.append(dict(
                w=w,
                z_active=z[active & ~new].mean(0), z_idle=z[~active].mean(0) if (~active).any() else np.full(gru.H, np.nan),
                r_active=r[active & ~new].mean(0), r_idle=r[~active].mean(0) if (~active).any() else np.full(gru.H, np.nan),
            ))
        else:
            h2 = gru.step(h[:n], x)
        h[:n] = h2
        if keep:
            preds.append(gru.head(h2).astype(np.float16))
        if log and w % 50 == 0:
            log(f"  GRU window {w}/{upto}  ({time.time()-t0:.0f}s)")
    return preds, gates


# ----------------------------------------------------------------------------
# forecast quality (validation protocol)
# ----------------------------------------------------------------------------
def _auc(score: np.ndarray, label: np.ndarray) -> float:
    from scipy.stats import rankdata
    p = label.sum()
    if p == 0 or p == len(label):
        return float("nan")
    r = rankdata(score)
    return float((r[label > 0].sum() - p * (p + 1) / 2) / (p * (len(label) - p)))


def eval_forecasts(wt: WindowedTrace, preds, windows, pool: str = "active", max_n: int = 60_000, seed: int = 0):
    """Compare the GRU with simple baselines on held-out windows.

    pool='active'  : objects requested in window w (what a cache holds right now)
    pool='recent16': objects requested in any of the last 16 windows
    Metrics (mean over windows): Spearman vs next-window count; AUC for reuse in
    the next 16 windows.  Baselines: last-window count, cumulative count.
    """
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    cum = np.zeros(wt.n_obj, np.float32)
    last_active = np.full(wt.n_obj, -10**6, np.int32)
    ew_fast = np.zeros(wt.n_obj, np.float32)          # decayed-frequency baselines (decay 0.8 / 0.95 per window)
    ew_slow = np.zeros(wt.n_obj, np.float32)
    rows = {k: [] for k in ("gru_cnt", "gru_re4", "gru_re16", "last_count", "cum_count", "ewma_fast", "ewma_slow", "recency")}
    auc = {k: [] for k in rows}
    wset = set(windows)
    for w in range(max(windows) + 1):
        x, cnt = wt.features(w, cum, last_active)
        n = x.shape[0]
        ew_fast[:n] = 0.8 * ew_fast[:n] + cnt
        ew_slow[:n] = 0.95 * ew_slow[:n] + cnt
        if w not in wset:
            continue
        pool_mask = (cnt > 0) if pool == "active" else (w - last_active[:n] < 16)
        ids = np.nonzero(pool_mask)[0]
        if len(ids) > max_n:
            ids = rng.choice(ids, max_n, replace=False)
        y_cnt = wt.next_counts(w, n)[ids]
        y_re = wt.reuse_within(w, n, 16)[ids]
        p = (preds(w) if callable(preds) else preds[w])[ids].astype(np.float32)
        cand = dict(gru_cnt=p[:, 0], gru_re4=p[:, 1], gru_re16=p[:, 2],
                    last_count=cnt[ids], cum_count=cum[ids], ewma_fast=ew_fast[ids], ewma_slow=ew_slow[ids], recency=-(w - last_active[ids]).astype(np.float32))
        for k, s in cand.items():
            rho = spearmanr(s, y_cnt).statistic if np.ptp(s) > 0 and np.ptp(y_cnt) > 0 else float("nan")
            rows[k].append(rho)
            auc[k].append(_auc(s, y_re))
    return {k: dict(spearman_next_count=float(np.nanmean(rows[k])), auc_reuse16=float(np.nanmean(auc[k]))) for k in rows}
