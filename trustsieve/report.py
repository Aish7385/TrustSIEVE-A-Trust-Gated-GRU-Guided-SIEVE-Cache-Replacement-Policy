"""Turn a results JSON into files you can open without Python: CSV, Excel, PNG charts and one PDF.

    python -m trustsieve.report results/trustsieve/twitter.json report_out [gru_weights.npz]
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from . import analysis as A

BLUE, GRAY, CORAL, LIGHT = "#2a78d6", "#8a8984", "#d85a30", "#c9c7bf"
COLS = ["Cache size", "Policy", "Total requests", "Hits", "Misses", "Hit ratio", "Miss ratio",
        "Byte hit ratio", "Byte miss ratio", "Fewer misses than SIEVE (%)", "Run time (s)"]


def frames(res: dict, include_drift: bool = False, all_policies: bool = False) -> dict:
    """{cache size label: DataFrame} with hit/miss counts and ratios for every policy on the test windows."""
    m = res["meta"]; lo, hi = m["test_windows"]
    reqs, byts = np.asarray(res["reqs_per_win"], float), np.asarray(res["bytes_per_win"], float)
    n_req, n_byte = int(reqs[lo:hi].sum()), float(byts[lo:hi].sum())
    out = {}
    for frac, blk in res["sizes"].items():
        pol = blk["policies"]
        sv = int(np.sum(pol["Sieve"]["miss_n"][lo:hi]))
        rows = []
        for k, s in pol.items():
            if "|" in k and not include_drift:
                continue
            if not all_policies and k not in A.MAIN:
                continue
            mn = int(np.sum(s["miss_n"][lo:hi])); mb = float(np.sum(s["miss_b"][lo:hi]))
            rows.append({"Cache size": f"{float(frac):.0%}", "Policy": k, "Total requests": n_req, "Hits": n_req - mn,
                         "Misses": mn, "Hit ratio": 1 - mn / n_req, "Miss ratio": mn / n_req,
                         "Byte hit ratio": 1 - mb / n_byte, "Byte miss ratio": mb / n_byte,
                         "Fewer misses than SIEVE (%)": (sv - mn) / sv * 100, "Run time (s)": s.get("seconds")})
        out[frac] = pd.DataFrame(rows, columns=COLS).sort_values("Misses").reset_index(drop=True)
    return out


def _bars(ax, df, col, title, fmt):
    d = df.sort_values(col, ascending=(col == "Miss ratio")).iloc[::-1]
    colors = [BLUE if p == "TrustSIEVE" else (LIGHT if p == "Belady" else GRAY) for p in d.Policy]
    ax.barh(d.Policy, d[col], color=colors)
    lo, hi = d[col].min(), d[col].max()
    ax.set_xlim(max(0, lo - (hi - lo) * 1.2), hi + (hi - lo) * 0.35)
    for y, v in enumerate(d[col]):
        ax.text(v, y, " " + fmt % v, va="center", fontsize=8)
    ax.set_title(title, fontsize=10); ax.tick_params(labelsize=8); ax.set_xlabel("axis does not start at zero", fontsize=7, color="#6b6a66")
    for s in ("top", "right"): ax.spines[s].set_visible(False)


def make_charts(res: dict, fr: dict, outdir: str) -> list:
    paths = []
    n = len(fr)
    for col, name, ttl in (("Miss ratio", "miss_ratio", "Object miss ratio (lower is better)"),
                           ("Hit ratio", "hit_ratio", "Object hit ratio (higher is better)")):
        fig, ax = plt.subplots(1, n, figsize=(5.2 * n, 4.6), squeeze=False)
        for i, (f, df) in enumerate(fr.items()):
            _bars(ax[0][i], df, col, f"{float(f):.0%} cache", "%.4f")
        fig.suptitle(ttl + "  |  blue = TrustSIEVE, pale = Belady (ideal, sees the future)", fontsize=11)
        fig.tight_layout(); p = os.path.join(outdir, f"chart_{name}.png"); fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    keep = ["TrustSIEVE", "PA-Cache", "S3FIFO", "Sieve"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    pols = [p for p in keep if p != "Sieve" and p in set(next(iter(fr.values())).Policy)]
    w = 0.8 / len(pols)
    for j, pn in enumerate(pols):
        vals = [float(df.loc[df.Policy == pn, "Fewer misses than SIEVE (%)"].iloc[0]) for df in fr.values()]
        xs = np.arange(n) + j * w - 0.4 + w / 2
        ax.bar(xs, vals, w * 0.92, label=pn, color=BLUE if pn == "TrustSIEVE" else [GRAY, "#ba7517", CORAL, "#5f5e5a"][j % 4])
        for x, v in zip(xs, vals): ax.text(x, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(n)); ax.set_xticklabels([f"{float(f):.0%} cache" for f in fr])
    ax.axhline(0, color="black", lw=0.8); ax.set_ylabel("% fewer object misses than SIEVE"); ax.legend(fontsize=8, ncol=3)
    ax.set_title("Gain over SIEVE (higher is better)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); p = os.path.join(outdir, "chart_gain_vs_sieve.png"); fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    fig, ax = plt.subplots(1, n, figsize=(4.6 * n, 3.4), squeeze=False)
    for i, f in enumerate(res["sizes"]):
        ax[0][i].plot(res["sizes"][f]["policies"]["TrustSIEVE"]["g_traj"], color=BLUE, lw=2)
        ax[0][i].set_ylim(0, 1); ax[0][i].set_title(f"trust in the GRU (g), {float(f):.0%} cache", fontsize=10); ax[0][i].set_xlabel("window")
    fig.tight_layout(); p = os.path.join(outdir, "chart_trust_gate.png"); fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    dw = res["meta"].get("drift_window"); mid = list(res["sizes"])[len(res["sizes"]) // 2]
    keys = [("TrustSIEVE", "TrustSIEVE, GRU intact", BLUE), (f"TrustSIEVE | adversarial from w{dw}", "TrustSIEVE, GRU inverted", "#0d3f7e"),
            (f"TS RNN-only | adversarial from w{dw}", "always trust GRU, GRU inverted", CORAL), ("TS core (g=0)", "SIEVE + counter (no GRU)", "#1baf7a")]
    if all(k in res["sizes"][mid]["policies"] for k, _, _ in keys):
        fig, ax = plt.subplots(figsize=(8.5, 4))
        for k, lab, c in keys:
            g = A.rolling_gain(res, mid, k); ax.plot(g.window, g.gain, label=lab, color=c, lw=2)
        ax.axvline(dw, ls=":", color="gray"); ax.axhline(0, color="black", lw=0.6)
        ax.set_xlabel("window"); ax.set_ylabel("% fewer misses than SIEVE (rolling)"); ax.legend(fontsize=8)
        ax.set_title(f"Drift test at window {dw}, {float(mid):.0%} cache")
        fig.tight_layout(); p = os.path.join(outdir, "chart_drift_test.png"); fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    return paths


def _table_page(pdf, frac, df, meta):
    fig, ax = plt.subplots(figsize=(11.7, 8.3)); ax.axis("off")
    ax.set_title(f"Cache size {float(frac):.0%} of unique bytes  -  test windows {meta['test_windows'][0]}-{meta['test_windows'][1]}", fontsize=13, loc="left")
    show = df.drop(columns=["Cache size"]).copy()
    for c in ("Total requests", "Hits", "Misses"): show[c] = show[c].map("{:,}".format)
    for c in ("Hit ratio", "Miss ratio", "Byte hit ratio", "Byte miss ratio"): show[c] = show[c].map("{:.4f}".format)
    show["Fewer misses than SIEVE (%)"] = show["Fewer misses than SIEVE (%)"].map("{:+.1f}".format)
    heads = [c.replace("Fewer misses than SIEVE (%)", "Fewer misses\nvs SIEVE (%)").replace("Total requests", "Total\nrequests")
             .replace("Byte hit ratio", "Byte hit\nratio").replace("Byte miss ratio", "Byte miss\nratio") for c in show.columns]
    tb = ax.table(cellText=show.values, colLabels=heads, loc="upper center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.auto_set_column_width(list(range(len(heads)))); tb.scale(1, 1.6)
    for c in range(len(heads)): tb[0, c].set_height(tb[0, c].get_height() * 1.5)
    for (r, c), cell in tb.get_celld().items():
        if r == 0: cell.set_facecolor("#e6f1fb"); cell.set_text_props(weight="bold")
        elif show.iloc[r - 1]["Policy"] == "TrustSIEVE": cell.set_facecolor("#dbeafe")
    pdf.savefig(fig); plt.close(fig)


def make_report(res_path: str, outdir: str, weights: str | None = None) -> list:
    os.makedirs(outdir, exist_ok=True)
    res = A.load(res_path); fr = frames(res)
    allf = pd.concat(fr.values(), ignore_index=True)
    allf.to_csv(os.path.join(outdir, "results_table.csv"), index=False)
    with pd.ExcelWriter(os.path.join(outdir, "results_table.xlsx")) as xw:
        for f, df in fr.items(): df.to_excel(xw, sheet_name=f"{float(f):.0%} cache", index=False)
        pd.concat(frames(res, False, True).values(), ignore_index=True).to_excel(xw, sheet_name="appendix all policies", index=False)
        frames(res, True)[list(fr)[0]].to_excel(xw, sheet_name="with drift tests (first size)", index=False)
    charts = make_charts(res, fr, outdir)
    with PdfPages(os.path.join(outdir, "report.pdf")) as pdf:
        for f, df in fr.items(): _table_page(pdf, f, df, res["meta"])
        for p in charts:
            fig = plt.figure(figsize=(11.7, 8.3)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
            ax.imshow(plt.imread(p)); pdf.savefig(fig); plt.close(fig)
    files = ["results_table.csv", "results_table.xlsx", "report.pdf"] + [os.path.basename(p) for p in charts]
    if weights and os.path.exists(weights):
        z = np.load(weights); lines = ["GRU weights (gru_weights.npz). A .npz file is a zip of NumPy arrays, so it cannot be opened by double-clicking.",
                                       "These are the arrays inside it:", ""]
        for k in z.files: lines.append(f"  {k:8s} shape {tuple(z[k].shape)}   min {z[k].min():+.3f}  max {z[k].max():+.3f}")
        lines += ["", "Load it in Python:   import numpy as np; w = np.load('gru_weights.npz'); print(w.files)"]
        open(os.path.join(outdir, "gru_weights_summary.txt"), "w").write("\n".join(lines)); files.append("gru_weights_summary.txt")
    return files


if __name__ == "__main__":
    if len(sys.argv) < 3: sys.exit("usage: python -m trustsieve.report results.json out_dir [gru_weights.npz]")
    print("\n".join(make_report(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)))
