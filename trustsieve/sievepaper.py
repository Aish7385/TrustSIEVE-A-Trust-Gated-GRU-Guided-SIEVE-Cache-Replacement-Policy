"""Compare TrustSIEVE with SIEVE on the datasets used in the SIEVE paper (NSDI'24), plus any extra traces.

The SIEVE paper reports each algorithm's miss-ratio reduction relative to FIFO, per dataset. This module computes the
same quantity for SIEVE and TrustSIEVE with the same simulator on the same trace, and the direct gain of TrustSIEVE over SIEVE
with a 95% interval. One figure (PNG) and one table (CSV) are written.

Usage:  python -m trustsieve.sievepaper out_dir results_a.json results_b.json ...
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import analysis as A

# datasets used in the SIEVE paper that are public (Table 1 of the paper); the others are extra checks
PAPER = {"twitter": "Twitter KV (cluster 52)", "wiki": "Wiki CDN", "metacdn": "Meta CDN", "metakv": "Meta KV", "tencent": "Tencent Photo"}
EXTRA = {"twitter17": "Twitter KV (cluster 17)", "small": "Small trace (MSR web_2)"}
ORDER = list(PAPER) + list(EXTRA)
COL = {"SIEVE": "#7f7f7f", "S3-FIFO": "#009e73", "TrustSIEVE": "#0072b2"}


def _key(path: str) -> str:
    b = os.path.basename(path)
    return b[len("trustsieve_"):-len(".json")] if b.startswith("trustsieve_") and b.endswith(".json") else os.path.splitext(b)[0]


def collect(paths: list) -> pd.DataFrame:
    rows = []
    for p in paths:
        k = _key(p); res = A.load(p)
        for frac in res["sizes"]:
            t = A.table(res, frac).set_index("policy")
            if "TrustSIEVE" not in t.index:
                continue
            ci = A.bootstrap(res, frac, "TrustSIEVE")["obj"]
            fifo = t.obj_miss.get("FIFO", np.nan)
            red = lambda x: (fifo - x) / fifo * 100 if fifo == fifo else np.nan
            rows.append(dict(dataset=k, label={**PAPER, **EXTRA}.get(k, k), in_sieve_paper=k in PAPER, cache_frac=float(frac),
                             requests_counted=int(np.sum(np.asarray(res["reqs_per_win"], float)[res["meta"]["test_windows"][0]:res["meta"]["test_windows"][1]])),
                             fifo_miss=fifo, sieve_miss=t.obj_miss["Sieve"], s3fifo_miss=t.obj_miss.get("S3FIFO", np.nan), trustsieve_miss=t.obj_miss["TrustSIEVE"],
                             sieve_vs_fifo_pct=red(t.obj_miss["Sieve"]), s3fifo_vs_fifo_pct=red(t.obj_miss.get("S3FIFO", np.nan)),
                             trustsieve_vs_fifo_pct=red(t.obj_miss["TrustSIEVE"]),
                             trustsieve_vs_sieve_pct=t.obj_gain["TrustSIEVE"], ci_lo=ci[0], ci_hi=ci[1],
                             s3fifo_vs_sieve_pct=t.obj_gain.get("S3FIFO", np.nan)))
    df = pd.DataFrame(rows)
    if len(df):
        df["o"] = df.dataset.map(lambda k: ORDER.index(k) if k in ORDER else 99)
        df = df.sort_values(["cache_frac", "o"]).drop(columns="o").reset_index(drop=True)
    return df


def make_comparison(paths: list, outdir: str) -> list:
    os.makedirs(outdir, exist_ok=True)
    df = collect(paths)
    if df.empty:
        raise SystemExit("no usable results files")
    df.round(4).to_csv(os.path.join(outdir, "sieve_paper_comparison.csv"), index=False)
    fracs = sorted(df.cache_frac.unique()); has_fifo = df.fifo_miss.notna().any()
    nr = 2 if has_fifo else 1
    fig, axes = plt.subplots(nr, len(fracs), figsize=(max(7.5, 5.6 * len(fracs) + 0.8), 3.9 * nr + 0.9), squeeze=False)
    for j, f in enumerate(fracs):
        d = df[df.cache_frac == f].reset_index(drop=True); x = np.arange(len(d))
        r = 0
        if has_fifo:
            ax = axes[0][j]; w = 0.26
            for i, (nm, col) in enumerate((("SIEVE", "sieve_vs_fifo_pct"), ("S3-FIFO", "s3fifo_vs_fifo_pct"), ("TrustSIEVE", "trustsieve_vs_fifo_pct"))):
                ax.bar(x + (i - 1) * w, d[col], w, label=nm, color=COL[nm])
            ax.axhline(0, color="k", lw=.6); ax.set_title(f"Miss-ratio reduction vs FIFO, cache = {f:.0%} of footprint", fontsize=10)
            ax.set_ylabel("% fewer object misses than FIFO"); ax.set_xticks(x); ax.set_xticklabels([])
            if j == 0: ax.legend(fontsize=8)
            r = 1
        ax = axes[r][j]
        cols = ["#0072b2" if p else "#56b4e9" for p in d.in_sieve_paper]
        ax.bar(x, d.trustsieve_vs_sieve_pct, 0.55, color=cols, yerr=[d.trustsieve_vs_sieve_pct - d.ci_lo, d.ci_hi - d.trustsieve_vs_sieve_pct], capsize=3, ecolor="#333")
        for xi, v, hi, lo in zip(x, d.trustsieve_vs_sieve_pct, d.ci_hi, d.ci_lo): ax.text(xi + 0.3, v, f"{v:+.1f}", ha="left", va="center", fontsize=8)
        ax.axhline(0, color="k", lw=.6); ax.set_ylabel("% fewer misses than SIEVE (95% interval)")
        ax.set_title(f"TrustSIEVE vs SIEVE, cache = {f:.0%}", fontsize=10)
        ax.set_xticks(x); ax.set_xticklabels([l + ("" if p else "\n(extra)") for l, p in zip(d.label, d.in_sieve_paper)], rotation=20, ha="right", fontsize=8)
    fig.suptitle("TrustSIEVE on the datasets of the SIEVE paper\n(same simulator and trace; last 60% of each trace)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    png = os.path.join(outdir, "sieve_paper_comparison.png"); fig.savefig(png, dpi=150); plt.close(fig)
    return ["sieve_paper_comparison.png", "sieve_paper_comparison.csv"]


if __name__ == "__main__":
    if len(sys.argv) < 3: sys.exit("usage: python -m trustsieve.sievepaper out_dir results.json [results.json ...]")
    print("\n".join(make_comparison(sys.argv[2:], sys.argv[1])))
