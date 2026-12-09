"""Experiment harness: native libCacheSim policies + TrustSIEVE variants, per-window miss series."""
from __future__ import annotations
import numpy as np
import libcachesim as lcs
from .data import WindowedTrace
from .tables import PredTable
from .plugin import TSConfig, run_trustsieve

NATIVE = ["Sieve", "S3FIFO", "Belady", "FIFO"]      # the comparison set; LRU, ARC, GDSF, LHD, GLCache etc. can still be passed with --native


def make_reader(path):
    return lcs.TraceReader(trace=path, trace_type=lcs.TraceType.ORACLE_GENERAL_TRACE)


def window_totals(wt: WindowedTrace, n_req: int):
    W = wt.window
    n_win = (n_req + W - 1) // W
    reqs = np.array([min(W, n_req - w * W) for w in range(n_win)], dtype=np.int64)
    starts = np.arange(n_win) * W
    byts = np.add.reduceat(wt.req_size[:n_req], starts)
    return reqs, byts


def native_series(name: str, wt: WindowedTrace, path: str, cache_bytes: int, n_req: int) -> dict:
    reqs, byts = window_totals(wt, n_req)
    c = getattr(lcs, name)(cache_bytes)
    rd = make_reader(path)
    mn, mb = [], []
    for w in range(len(reqs)):
        om, bm = c.process_trace(rd, w * wt.window, int(reqs[w]))
        mn.append(om * reqs[w]); mb.append(bm * byts[w])
    return dict(miss_n=[float(x) for x in mn], miss_b=[float(x) for x in mb])


def ratio(series: dict, wt: WindowedTrace, n_req: int, lo: int, hi: int):
    reqs, byts = window_totals(wt, n_req)
    hi = min(hi, len(reqs))
    return (float(np.sum(series["miss_n"][lo:hi]) / reqs[lo:hi].sum()),
            float(np.sum(series["miss_b"][lo:hi]) / byts[lo:hi].sum()))


def plugin_series(wt, table, path, cache_bytes, cfg: TSConfig, n_req: int) -> dict:
    return run_trustsieve(wt, table, cache_bytes, cfg, max_requests=n_req, reader=make_reader(path))
