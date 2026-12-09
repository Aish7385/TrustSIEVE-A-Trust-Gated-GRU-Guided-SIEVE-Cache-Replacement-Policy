"""Turn the saved per-window series into the numbers the dashboard and README report."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd


def load(path: str) -> dict:
    return json.load(open(path))


def _ratio(series, reqs, byts, lo, hi):
    mn = np.asarray(series["miss_n"][lo:hi]); mb = np.asarray(series["miss_b"][lo:hi])
    return mn.sum() / reqs[lo:hi].sum(), mb.sum() / byts[lo:hi].sum()


def table(res: dict, frac: str, lo: int | None = None, hi: int | None = None) -> pd.DataFrame:
    """One row per policy: miss ratios and % fewer misses than SIEVE on windows [lo, hi) (default: test segment)."""
    m = res["meta"]
    lo = m["test_windows"][0] if lo is None else lo
    hi = m["test_windows"][1] if hi is None else hi
    reqs, byts = np.asarray(res["reqs_per_win"], float), np.asarray(res["bytes_per_win"], float)
    pol = res["sizes"][frac]["policies"]
    bo, bb = _ratio(pol["Sieve"], reqs, byts, lo, hi)
    rows = []
    for k, s in pol.items():
        o, b = _ratio(s, reqs, byts, lo, hi)
        rows.append(dict(policy=k, obj_miss=o, byte_miss=b, obj_gain=(bo - o) / bo * 100, byte_gain=(bb - b) / bb * 100))
    return pd.DataFrame(rows)


def bootstrap(res: dict, frac: str, policy: str, lo=None, hi=None, block=10, n=400, seed=0):
    """Paired moving-block bootstrap over windows: 95% CI of % fewer misses than SIEVE (object, byte)."""
    m = res["meta"]
    lo = m["test_windows"][0] if lo is None else lo
    hi = m["test_windows"][1] if hi is None else hi
    reqs, byts = np.asarray(res["reqs_per_win"], float)[lo:hi], np.asarray(res["bytes_per_win"], float)[lo:hi]
    pol = res["sizes"][frac]["policies"]
    sn, sb = np.asarray(pol["Sieve"]["miss_n"][lo:hi]), np.asarray(pol["Sieve"]["miss_b"][lo:hi])
    pn, pb = np.asarray(pol[policy]["miss_n"][lo:hi]), np.asarray(pol[policy]["miss_b"][lo:hi])
    T = hi - lo
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    go, gb = [], []
    for _ in range(n):
        st = rng.integers(0, T - block + 1, nb)
        idx = (st[:, None] + np.arange(block)[None, :]).ravel()[:T]
        go.append((sn[idx].sum() - pn[idx].sum()) / sn[idx].sum() * 100)
        gb.append((sb[idx].sum() - pb[idx].sum()) / sb[idx].sum() * 100)
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return dict(obj=q(go), byte=q(gb))


def rolling_gain(res: dict, frac: str, policy: str, span: int = 10, metric: str = "obj") -> pd.DataFrame:
    """% fewer misses than SIEVE, pooled over a trailing span of windows."""
    reqs, byts = np.asarray(res["reqs_per_win"], float), np.asarray(res["bytes_per_win"], float)
    pol = res["sizes"][frac]["policies"]
    key, den = ("miss_n", reqs) if metric == "obj" else ("miss_b", byts)
    s = np.asarray(pol["Sieve"][key]); p = np.asarray(pol[policy][key])
    cs, cp = np.cumsum(s), np.cumsum(p)
    out = []
    for w in range(len(s)):
        a = max(0, w - span + 1)
        ss = cs[w] - (cs[a - 1] if a else 0); pp = cp[w] - (cp[a - 1] if a else 0)
        out.append((w, (ss - pp) / ss * 100))
    return pd.DataFrame(out, columns=["window", "gain"])


MAIN = ("TrustSIEVE", "PA-Cache", "Sieve", "S3FIFO", "Belady")  # the comparison set: ours, the learned baseline, the base policy, the strongest non-learning rival, the optimum


def summary_text(res: dict, include_drift: bool = False, all_policies: bool = False) -> str:
    """Terminal table per cache size: misses, miss ratio and hit ratio (objects and bytes) for every policy on the test windows."""
    m = res["meta"]
    lo, hi = m["test_windows"]
    reqs, byts = np.asarray(res["reqs_per_win"], float), np.asarray(res["bytes_per_win"], float)
    n_req, n_byte = int(reqs[lo:hi].sum()), float(byts[lo:hi].sum())
    out = [f"Test segment: windows {lo}-{hi} of {m['n_win']} ({n_req:,} requests, {n_byte/1e9:.2f} GB requested). "
           f"The GRU never trained on these.", "Lower miss ratio = better; hit ratio = 1 - miss ratio; 'vs SIEVE' = % fewer object misses."]
    for frac, blk in res["sizes"].items():
        pol = blk["policies"]
        sv = int(np.sum(pol["Sieve"]["miss_n"][lo:hi]))
        rows = []
        for k, s in pol.items():
            if "|" in k and not include_drift:
                continue
            if not all_policies and k not in MAIN:
                continue
            mn = int(np.sum(s["miss_n"][lo:hi])); mb = float(np.sum(s["miss_b"][lo:hi]))
            rows.append(dict(Policy=k, Misses=f"{mn:,}", **{"Obj miss": f"{mn/n_req:.4f}", "Obj hit": f"{1-mn/n_req:.4f}",
                         "Byte miss": f"{mb/n_byte:.4f}", "Byte hit": f"{1-mb/n_byte:.4f}", "vs SIEVE": f"{(sv-mn)/sv*100:+.1f}%", "Time(s)": s.get("seconds", "-")}, _k=mn))
        rows.sort(key=lambda r: r.pop("_k"))
        out += ["", f"=== Cache size {float(frac):.0%} of unique bytes ({blk['cache_bytes']/1e6:.2f} MB) ===",
                pd.DataFrame(rows).to_string(index=False)]
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        sys.exit("usage: python -m trustsieve.analysis results/trustsieve/twitter.json [--all]   (--all also lists LRU, ARC, GDSF, LHD, GLCache and the ablation variants)")
    print(summary_text(load(sys.argv[1]), all_policies="--all" in sys.argv))
