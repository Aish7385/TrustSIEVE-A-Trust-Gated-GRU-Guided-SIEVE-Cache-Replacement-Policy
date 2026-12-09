"""TrustSIEVE as a libCacheSim PluginCache.

Eviction = SIEVE hand + 2-bit hit counter + ghost-list return protection, but the
"keep or evict" verdict on the object under the hand blends two opinions:

    s(o) = (1-g) * c(o)/cmax  +  g * q(o)          evict iff s(o) < theta

    c(o)  hit counter (what SIEVE knows)
    q(o)  GRU-predicted popularity, rank-normalised among current residents (what the RNN thinks)
    g     TRUST in the RNN, learned online by Hedge over experts g in G, rewarded by ghost-list feedback

g = 0 is the SIEVE-with-counter core; g = 1 is pure RNN-guided SIEVE.
"""
from __future__ import annotations
import math
from collections import OrderedDict
from dataclasses import dataclass, field, asdict
import numpy as np
import libcachesim as lcs
from .data import WindowedTrace
from .tables import PredTable


@dataclass
class TSConfig:
    name: str = "TrustSIEVE"
    g_fixed: float | None = None         # None -> learn the trust gate with Hedge
    theta: float = 0.20
    cmax: int = 3
    ghost_frac: float = 1.0              # ghost bytes / cache bytes
    return_protect: bool = True
    use_ghost: bool = True
    head: int = 2                        # 0 count, 1 reuse@4, 2 reuse@16
    experts: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)
    gate: str = "auc"                    # 'auc' (online forecast reliability) | 'ghost' (v1: ghost-list feedback only)
    eta: float = 0.05                    # ghost gate: Hedge step per event
    lam: float = 0.25                    # ghost gate: waste cost of keeping an object that never came back
    share: float = 1e-3                  # ghost gate: fixed-share mixing
    eta_auc: float = 10.0                # auc gate: Hedge step per window (losses are 1-AUC, differences ~0.05)
    share_auc: float = 0.02              # auc gate: fixed share, lets trust come back after a bad patch
    trust_cost: float = 0.04             # auc gate: loss added per unit of g, so trust has to be earned by a real AUC lead
    auc_max: int = 30_000                # residents sampled per window for the AUC
    corrupt: str | None = None           # None | 'shuffle' | 'invert'  (stale/wrong-model stress test)
    corrupt_from: int = 0                # window index where the model starts to lie
    seed: int = 0


class _Node:
    __slots__ = ("id", "cid", "size", "c", "prev", "next")

    def __init__(self, i, cid, sz, c):
        self.id = i; self.cid = cid; self.size = sz; self.c = c; self.prev = None; self.next = None


class _State:
    pass


def run_trustsieve(wt: WindowedTrace, table: PredTable | None, cache_bytes: int, cfg: TSConfig,
                   max_requests: int | None = None, reader=None) -> dict:
    """Simulate one TrustSIEVE configuration; returns per-window miss series + gate trajectory."""
    W, N = wt.window, (wt.n_req if max_requests is None else max_requests)
    cmax, theta = cfg.cmax, cfg.theta
    inv_c = 1.0 / cmax
    experts = list(cfg.experts)
    K = len(experts)
    learn = cfg.g_fixed is None
    rng = np.random.default_rng(cfg.seed)
    d = _State()
    d.m = {}; d.head = None; d.tail = None; d.hand = None
    d.n = 0; d.nb = W; d.cw = 0
    d.tv = None; d.nt = 0; d.qtab = [0.5] * 256; d.vcold = 128
    d.ghost = OrderedDict(); d.ghost_bytes = 0
    d.ghost_cap = int(cfg.ghost_frac * cache_bytes)
    d.w = [1.0 / K] * K
    d.g = cfg.g_fixed if not learn else sum(wk * gk for wk, gk in zip(d.w, experts))
    n_win = (N + W - 1) // W
    d.miss_n = [0] * n_win; d.miss_b = [0] * n_win
    d.g_traj = []; d.ghost_hit = [0] * n_win; d.evictions = [0] * n_win
    d.w_traj = []
    d.hw = {}                                   # hits per resident this window (auc gate)
    d.snap = None
    d.auc_traj = []
    use_auc = learn and cfg.gate == "auc"
    use_ghost_gate = learn and cfg.gate == "ghost"
    oid = wt.oid
    use_table = table is not None and (learn or cfg.g_fixed > 0)

    # -------- window boundary: refresh the GRU view of the residents ------------------
    def boundary():
        w = d.n // W - 1
        d.nb += W
        d.cw = d.n // W
        d.g_traj.append(d.g)
        d.w_traj.append(list(d.w))
        if not use_table:
            return
        v = np.asarray(table.window(w, cfg.head))
        if cfg.corrupt and w >= cfg.corrupt_from:
            v = rng.permutation(v) if cfg.corrupt == "shuffle" else (255 - v)
        d.tv = v; d.nt = len(v)
        if use_auc and d.snap is not None:
            auc_update()
        res = np.fromiter((nd.cid for nd in d.m.values()), dtype=np.int64, count=len(d.m))
        res = res[res < d.nt]
        vals = v[res]
        cnt = np.bincount(vals, minlength=256).astype(np.float64)
        less = np.cumsum(cnt) - cnt
        R = max(len(vals), 1)
        d.qtab = (less / R).tolist()          # ties share the *lowest* rank of their group (conservative)
        lo = int(wt.n_seen[w - 1]) if w > 0 else 0
        hi = int(wt.n_seen[w])
        d.vcold = int(np.median(v[lo:hi])) if hi > lo else 128
        if use_auc:
            take_snapshot()

    def take_snapshot():
        """Freeze every resident's two opinions now; next boundary we check who was right."""
        nodes = list(d.m.values())
        if len(nodes) > cfg.auc_max:
            idx = rng.choice(len(nodes), cfg.auc_max, replace=False)
            nodes = [nodes[i] for i in idx]
        nt, tvv, qt, vc = d.nt, d.tv, d.qtab, d.vcold
        ids = [nd.id for nd in nodes]
        a = np.fromiter((nd.c * inv_c for nd in nodes), dtype=np.float64, count=len(nodes))
        q = np.fromiter((qt[tvv[nd.cid] if nd.cid < nt else vc] for nd in nodes), dtype=np.float64, count=len(nodes))
        d.snap = (ids, a, q)
        d.snap_cid = np.array([nd.cid for nd in nodes]); d.snap_v = d.tv
        d.hw = {}

    def auc_update():
        """Hedge step: expert g is scored by how well (1-g)*counter + g*q ranked which residents got hit this window."""
        from scipy.stats import rankdata
        ids, a, q = d.snap
        hw = d.hw
        y = np.fromiter((1.0 if i in hw else 0.0 for i in ids), dtype=np.float64, count=len(ids))
        P = y.sum(); Nn = len(y)
        if P < 20 or P > Nn - 20:
            d.auc_traj.append(None)
            return
        row = []
        for k in range(K):
            sk = (1.0 - experts[k]) * a + experts[k] * q
            r = rankdata(sk)
            row.append(float((r[y > 0].sum() - P * (P + 1) / 2) / (P * (Nn - P))))
        d.auc_traj.append(row)
        if len(d.auc_traj) == 150:
            d.dbg = (a.copy(), q.copy(), y.copy(), d.snap_cid.copy(), np.array(d.snap_v))
        w = d.w
        for k in range(K):
            w[k] *= math.exp(-cfg.eta_auc * (1.0 - row[k] + cfg.trust_cost * experts[k]))
        tot = sum(w); al = cfg.share_auc / K
        for k in range(K):
            w[k] = (1 - cfg.share_auc) * w[k] / tot + al
        d.g = sum(wk * gk for wk, gk in zip(w, experts))

    def hedge(votes_evict: int, returned: bool):
        """Ghost feedback: returned=True -> eviction was wrong; False -> it was right."""
        if not use_ghost_gate:
            return
        w, eta = d.w, cfg.eta
        for k in range(K):
            ev = (votes_evict >> k) & 1
            loss = (1.0 if ev else 0.0) if returned else (0.0 if ev else cfg.lam)
            if loss:
                w[k] *= math.exp(-eta * loss)
        s = sum(w)
        a = cfg.share / K
        for k in range(K):
            w[k] = (1 - cfg.share) * w[k] / s + a
        d.g = sum(wk * gk for wk, gk in zip(w, experts))

    # -------- hooks ------------------------------------------------------------------
    def init(_p):
        return d

    def hit(dd, req):
        nd = d.m[req.obj_id]
        if nd.c < cmax:
            nd.c += 1
        if use_auc:
            d.hw[nd.id] = 1
        d.n += 1
        if d.n == d.nb:
            boundary()

    def miss(dd, req):
        i = req.obj_id
        sz = req.obj_size
        c0 = 0
        if use_auc:
            d.hw[i] = 1                       # requested again (even though we had evicted it): still a 'reuse'

        if cfg.use_ghost:
            ent = d.ghost.pop(i, None)
            if ent is not None:
                d.ghost_bytes -= ent[0]
                d.ghost_hit[d.cw] += 1
                hedge(ent[1], True)
                if cfg.return_protect:
                    c0 = 1
        nd = _Node(i, int(oid[d.n]), sz, c0)
        d.m[i] = nd
        nd.next = d.head
        if d.head is not None:
            d.head.prev = nd
        d.head = nd
        if d.tail is None:
            d.tail = nd
        d.miss_n[d.cw] += 1
        d.miss_b[d.cw] += sz
        d.n += 1
        if d.n == d.nb:
            boundary()

    def evict(dd, req):
        node = d.hand if d.hand is not None else d.tail
        g = d.g
        one_g = 1.0 - g
        qtab, tv, nt, vcold = d.qtab, d.tv, d.nt, d.vcold
        limit = len(d.m) if g == 0.0 else min(len(d.m), 256)   # hard stop so a flat score can't spin the hand
        scanned = 0
        while True:
            a = node.c * inv_c
            if g > 0.0 and tv is not None:
                cid = node.cid
                qq = qtab[tv[cid] if cid < nt else vcold]
                s = one_g * a + g * qq
            else:
                qq = 0.5
                s = a
            if s >= theta and scanned < limit:
                if node.c:
                    node.c -= 1
                node = node.prev if node.prev is not None else d.tail
                scanned += 1
                continue
            break
        # who would have evicted it?
        mask = 0
        if cfg.use_ghost and use_ghost_gate:
            qv = qq if tv is not None else 0.5
            for k in range(K):
                gk = experts[k]
                if (1.0 - gk) * a + gk * qv < theta:
                    mask |= 1 << k
        d.hand = node.prev
        # unlink
        if node.prev is not None:
            node.prev.next = node.next
        else:
            d.head = node.next
        if node.next is not None:
            node.next.prev = node.prev
        else:
            d.tail = node.prev
        del d.m[node.id]
        d.evictions[d.cw] += 1
        if cfg.use_ghost:
            d.ghost[node.id] = (node.size, mask)
            d.ghost_bytes += node.size
            while d.ghost_bytes > d.ghost_cap and d.ghost:
                _, (sz0, m0) = d.ghost.popitem(last=False)
                d.ghost_bytes -= sz0
                hedge(m0, False)
        return node.id

    def remove(dd, oid_):
        nd = d.m.get(oid_)
        if nd is not None:
            if d.hand is nd:
                d.hand = nd.prev
            if nd.prev is not None:
                nd.prev.next = nd.next
            else:
                d.head = nd.next
            if nd.next is not None:
                nd.next.prev = nd.prev
            else:
                d.tail = nd.prev
            del d.m[oid_]

    cache = lcs.PluginCache(cache_bytes, init, hit, miss, evict, remove,
                            cache_free_hook=lambda _d: None, cache_name=cfg.name)
    if reader is None:
        raise ValueError("pass a libcachesim reader")
    cache.process_trace(reader, 0, N)
    assert d.n == N, f"hook count {d.n} != requests {N}"
    return dict(cfg=asdict(cfg), cache_bytes=cache_bytes, miss_n=d.miss_n, miss_b=d.miss_b,
                g_traj=d.g_traj, w_traj=d.w_traj, auc_traj=d.auc_traj, dbg=getattr(d, 'dbg', None), ghost_hit=d.ghost_hit, evictions=d.evictions)
