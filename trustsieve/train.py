"""Train the GRU popularity model.  Runs on CPU or GPU (Colab).

    python -m trustsieve.train --trace twitter10m.oracleGeneral.bin --out runs/twitter
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
from .data import WindowedTrace
from . import model as M


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=25_000)
    ap.add_argument("--train-frac", type=float, default=0.30)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--n-seq", type=int, default=150_000)
    ap.add_argument("--max-requests", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import torch
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    os.makedirs(a.out, exist_ok=True)
    wt = WindowedTrace(a.trace, a.window, a.max_requests)
    t_tr = int(round(wt.n_win * a.train_frac)); t_va = int(round(wt.n_win * (a.train_frac + a.val_frac)))
    print(f"trace {wt.summary()}\ntrain windows [0,{t_tr})  val windows [{t_tr},{t_va})  device {dev}")
    if t_tr < 60:
        print(f"WARNING: only {t_tr} training windows. The GRU may extrapolate badly on later windows "
              f"(ages and counts beyond what it saw). Use a longer trace or a smaller --window. "
              f"TrustSIEVE's gate will protect the cache, but the gain will be small.")
    X, Y, Mk = M.build_sequences(wt, t_tr, a.n_seq, a.seed)
    t0 = time.time()
    net, hist = M.train_gru(X, Y, Mk, hidden=a.hidden, epochs=a.epochs, device=dev, seed=a.seed)
    train_s = time.time() - t0
    # PA-Cache baseline: same GRU, but it only sees the per-window request count (what PA-Cache's popularity RNN uses)
    wt.count_only = True
    Xp, Yp, Mp = M.build_sequences(wt, t_tr, a.n_seq, a.seed)
    t1 = time.time()
    netp, _ = M.train_gru(Xp, Yp, Mp, hidden=a.hidden, epochs=a.epochs, device=dev, seed=a.seed)
    pa_s = time.time() - t1
    np.savez(os.path.join(a.out, "pa_weights.npz"), **M.export_weights(netp))
    wt.count_only = False
    w = M.export_weights(net)
    np.savez(os.path.join(a.out, "gru_weights.npz"), **w)
    # validation: run the exported (NumPy) GRU causally over train+val windows
    gru = M.NumpyGRU(w)
    preds, _ = M.run_dense(wt, gru, upto=t_va - 2)
    val_w = list(range(t_tr, t_va - 1))
    ev = {pool: M.eval_forecasts(wt, preds, val_w, pool) for pool in ("active", "recent16")}
    meta = dict(trace=os.path.basename(a.trace), summary=wt.summary(), train_windows=[0, t_tr], val_windows=[t_tr, t_va],
                hidden=a.hidden, epochs=a.epochs, n_seq=int(X.shape[0]), device=dev, train_seconds=round(train_s, 1), pa_train_seconds=round(pa_s, 1),
                history=hist, validation=ev, window=a.window)
    json.dump(meta, open(os.path.join(a.out, "train_meta.json"), "w"), indent=1)
    for pool in ev:
        print(f"\nvalidation forecasts, pool={pool}")
        for k, v in ev[pool].items():
            print(f"  {k:11s} spearman {v['spearman_next_count']:.3f}  auc@16 {v['auc_reuse16']:.3f}")
    return meta


if __name__ == "__main__":
    main()
