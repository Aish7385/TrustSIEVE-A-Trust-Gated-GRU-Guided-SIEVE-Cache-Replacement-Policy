"""End-to-end experiment: libCacheSim natives + TrustSIEVE variants -> one results JSON.

    python -m trustsieve.run --trace twitter10m.oracleGeneral.bin --run-dir runs/twitter --out results.json
"""
from __future__ import annotations
import argparse, json, os, time
from dataclasses import replace
import numpy as np
from .data import WindowedTrace
from . import model as M, tables as T
from .plugin import TSConfig
from . import experiments as E

TRUST_COST = 0.04     # picked on the validation segment (clean gain, then robustness to a broken model; see README)
# chosen on the validation segment only (windows 30-40% of the trace); see README
FINAL = TSConfig(name="TrustSIEVE", gate="auc", theta=0.20, head=2, eta_auc=10.0, share_auc=0.02, trust_cost=TRUST_COST,
                 lam=0.10, cmax=3, ghost_frac=1.0)


# PA-Cache baseline: popularity-aware eviction. The forecaster predicts each object's next-window request count from its
# request-count history only; the cache evicts the least popular resident (g = 1 on head 0, no counter, no ghost list, no gate).
PA_CACHE = TSConfig(name="PA-Cache", g_fixed=1.0, head=0, use_ghost=False, return_protect=False)


def deq(tb, w):
    out = np.zeros((int(tb.n_seen[w]), 3), np.float32)
    for k in range(3):
        lo, hi = T.RANGES[k]
        out[:, k] = np.asarray(tb.window(w, k)).astype(np.float32) / 255 * (hi - lo) + lo
    return out


def variants(cfg: TSConfig, drift_at: int):
    return [
        ("TrustSIEVE", cfg),
        ("TS core (g=0)", replace(cfg, name="TS core (g=0)", g_fixed=0.0)),
        ("TS RNN-only (g=1)", replace(cfg, name="TS RNN-only (g=1)", g_fixed=1.0)),
        ("TS fixed g=0.5", replace(cfg, name="TS fixed g=0.5", g_fixed=0.5)),
        (f"TrustSIEVE | noise from w{drift_at}", replace(cfg, name="TS noise", corrupt="shuffle", corrupt_from=drift_at)),
        (f"TS RNN-only | noise from w{drift_at}", replace(cfg, name="TS g1 noise", g_fixed=1.0, corrupt="shuffle", corrupt_from=drift_at)),
        (f"TrustSIEVE | adversarial from w{drift_at}", replace(cfg, name="TS adv", corrupt="invert", corrupt_from=drift_at)),
        (f"TS RNN-only | adversarial from w{drift_at}", replace(cfg, name="TS g1 adv", g_fixed=1.0, corrupt="invert", corrupt_from=drift_at)),
    ]


# runs that do not depend on the learned gate can be copied from an earlier results file
GATE_FREE = ("TS core (g=0)", "TS RNN-only (g=1)", "TS fixed g=0.5")
V1 = "TS ghost-gate v1"


def gate_report(wt, run_dir, w_lo, w_hi, log):
    gru = M.NumpyGRU(dict(np.load(os.path.join(run_dir, "gru_weights.npz"))))
    _, gates = M.run_dense(wt, gru, upto=w_hi, keep=False, collect_gates=True, log=log)
    sel = [g for g in gates if w_lo <= g["w"] <= w_hi]
    zi = np.nanmean([g["z_idle"] for g in sel], 0); za = np.nanmean([g["z_active"] for g in sel], 0)
    ri = np.nanmean([g["r_idle"] for g in sel], 0); ra = np.nanmean([g["r_active"] for g in sel], 0)
    return dict(window_range=[w_lo, w_hi], hidden=int(gru.H),
                z_idle=zi.tolist(), z_active=za.tolist(), r_idle=ri.tolist(), r_active=ra.tolist(),
                z_idle_mean=float(zi.mean()), z_active_mean=float(za.mean()),
                r_idle_mean=float(ri.mean()), r_active_mean=float(ra.mean()),
                z_by_window=[float(np.nanmean(g["z_active"])) for g in gates],
                z_idle_by_window=[float(np.nanmean(g["z_idle"])) for g in gates])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True); ap.add_argument("--run-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=25_000)
    ap.add_argument("--sizes", default="0.01,0.05,0.10")
    ap.add_argument("--max-requests", type=int, default=None)
    ap.add_argument("--train-frac", type=float, default=0.30); ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--drift-frac", type=float, default=0.50)
    ap.add_argument("--native", default=",".join(E.NATIVE))
    ap.add_argument("--skip-gates", action="store_true")
    ap.add_argument("--skip-forecast", action="store_true", help="skip the forecast-quality table (needed for traces with millions of objects: stores one head only)")
    ap.add_argument("--heuristics", action="store_true", default=True, help="also run TrustSIEVE with count-based predictions instead of the GRU")
    ap.add_argument("--reuse", default=None, help="earlier results JSON: copy native + gate-free runs, keep its TrustSIEVE as the v1 ghost-gate")
    a = ap.parse_args(argv)
    log = lambda s: print(s, flush=True)
    wt = WindowedTrace(a.trace, a.window, a.max_requests)
    n_req = wt.n_req
    t_tr = int(round(wt.n_win * a.train_frac)); t_va = int(round(wt.n_win * (a.train_frac + a.val_frac)))
    drift_at = int(round(wt.n_win * a.drift_frac))
    tdir = os.path.join(a.run_dir, "table")
    if os.path.exists(os.path.join(tdir, "pred_u8.npy")):
        tb = T.PredTable.load(tdir)
    else:
        log("building prediction table ...")
        gru = M.NumpyGRU(dict(np.load(os.path.join(a.run_dir, "gru_weights.npz"))))
        tb = T.PredTable.build(wt, gru, log=log, heads=(0, 1, 2) if not a.skip_forecast else (FINAL.head,)); tb.save(tdir)
    reqs, byts = E.window_totals(wt, n_req)
    meta_train = json.load(open(os.path.join(a.run_dir, "train_meta.json")))
    out = dict(meta=dict(trace=os.path.basename(a.trace), summary=wt.summary(), window=a.window, n_win=wt.n_win,
                         train_windows=[0, t_tr], val_windows=[t_tr, t_va], test_windows=[t_va, wt.n_win],
                         drift_window=drift_at, final_config=FINAL.__dict__, hidden=meta_train["hidden"],
                         sizes_frac=[float(x) for x in a.sizes.split(",")], made=time.strftime("%Y-%m-%d %H:%M")),
               reqs_per_win=reqs.tolist(), bytes_per_win=[int(b) for b in byts], sizes={}, train=meta_train)
    save = lambda: json.dump(out, open(a.out, "w"))
    old = json.load(open(a.reuse)) if a.reuse else None
    if a.skip_forecast:
        out["forecast"] = {}
    elif old and "forecast" in old:
        out["forecast"] = old["forecast"]
    else:
        log("forecast quality ...")
        out["forecast"] = {}
        for nm, wins in (("validation", list(range(t_tr, t_va - 1))), ("test", list(range(t_va, wt.n_win - 1, 4)))):
            out["forecast"][nm] = {pool: M.eval_forecasts(wt, lambda w: deq(tb, w), wins, pool) for pool in ("active", "recent16")}
    save()
    if old and "gates" in old:
        out["gates"] = old["gates"]
    elif not a.skip_gates:
        log("gate statistics ...")
        out["gates"] = gate_report(wt, a.run_dir, t_tr, min(t_va + 40, wt.n_win - 1), log)
    save()
    fp = int(wt.size.sum())
    htabs = {}
    pa_tb = None
    pw = os.path.join(a.run_dir, "pa_weights.npz")
    if os.path.exists(pw):
        pdir = os.path.join(a.run_dir, "table_pa")
        if os.path.exists(os.path.join(pdir, "pred_u8.npy")):
            pa_tb = T.PredTable.load(pdir)
        else:
            log("building PA-Cache prediction table ...")
            wt.count_only = True
            pa_tb = T.PredTable.build(wt, M.NumpyGRU(dict(np.load(pw))), log=log, heads=(0,)); pa_tb.save(pdir)
            wt.count_only = False
    else:
        log("no pa_weights.npz in the run dir: PA-Cache is skipped (re-run trustsieve.train)")
    for frac in out["meta"]["sizes_frac"]:
        cb = int(fp * frac); res = {}
        log(f"=== cache {frac:.0%} = {cb/1e6:.2f} MB")
        prev = old["sizes"][str(frac)]["policies"] if old and str(frac) in old["sizes"] else {}
        for nm in a.native.split(","):
            if not nm:
                continue
            if nm in prev:
                res[nm] = prev[nm]; continue
            t0 = time.time(); res[nm] = E.native_series(nm, wt, a.trace, cb, n_req); res[nm]["seconds"] = round(time.time() - t0, 1)
            o, b = E.ratio(res[nm], wt, n_req, t_va, wt.n_win); log(f"  {nm:12s} test obj {o:.4f} byte {b:.4f}  {time.time()-t0:.0f}s")
        for k, v in prev.items():                       # v1 ghost-gate runs, kept as the failed first design
            if k == "TrustSIEVE" or k.startswith("TrustSIEVE |"):
                res[k.replace("TrustSIEVE", V1, 1)] = v
        for nm, cfg in variants(FINAL, drift_at):
            if nm in GATE_FREE or nm.startswith("TS RNN-only |"):
                if nm in prev:
                    res[nm] = prev[nm]; continue
            t0 = time.time(); r = E.plugin_series(wt, tb, a.trace, cb, cfg, n_req)
            res[nm] = dict(miss_n=r["miss_n"], miss_b=r["miss_b"], g_traj=r["g_traj"], w_traj=r["w_traj"],
                           auc_traj=r.get("auc_traj"), ghost_hit=r["ghost_hit"], evictions=r["evictions"], seconds=round(time.time() - t0, 1))
            o, b = E.ratio(res[nm], wt, n_req, t_va, wt.n_win); log(f"  {nm:42s} test obj {o:.4f} byte {b:.4f}  {time.time()-t0:.0f}s")
        if a.heuristics:
            for kind, label in (("cum", "TrustSIEVE (cumulative count, no GRU)"), ("ewma", "TrustSIEVE (decayed count, no GRU)")):
                if kind not in htabs:
                    htabs[kind] = T.heuristic_table(wt, kind)
                t0 = time.time(); r = E.plugin_series(wt, htabs[kind], a.trace, cb, replace(FINAL, name=label), n_req)
                res[label] = dict(miss_n=r["miss_n"], miss_b=r["miss_b"], g_traj=r["g_traj"], w_traj=r["w_traj"], seconds=round(time.time() - t0, 1))
                o, b = E.ratio(res[label], wt, n_req, t_va, wt.n_win); log(f"  {label:42s} test obj {o:.4f} byte {b:.4f}  {time.time()-t0:.0f}s")
        if pa_tb is not None:                           # PA-Cache baseline: count-only GRU forecast, evict the least popular
            t0 = time.time(); r = E.plugin_series(wt, pa_tb, a.trace, cb, PA_CACHE, n_req)
            res["PA-Cache"] = dict(miss_n=r["miss_n"], miss_b=r["miss_b"], g_traj=r["g_traj"], w_traj=r["w_traj"], seconds=round(time.time() - t0, 1))
            o, b = E.ratio(res["PA-Cache"], wt, n_req, t_va, wt.n_win); log(f"  {'PA-Cache':42s} test obj {o:.4f} byte {b:.4f}  {time.time()-t0:.0f}s")
        out["sizes"][str(frac)] = dict(cache_bytes=cb, policies=res)
        save()
    log("done")
    from .analysis import summary_text
    log("\n" + summary_text(out))


if __name__ == "__main__":
    main()
