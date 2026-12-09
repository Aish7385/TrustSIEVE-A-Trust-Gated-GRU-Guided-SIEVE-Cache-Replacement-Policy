# TrustSIEVE: A Trust-Gated, GRU-Guided SIEVE Cache Replacement Policy

**TrustSIEVE** is a cache eviction policy that combines the simple, robust **SIEVE** algorithm (NSDI '24) with a **GRU deep-learning model** that forecasts which objects will be requested again. A learned **trust gate** measures how accurate the forecast has been recently and lowers its influence when it stops matching reality, so the cache falls back to SIEVE instead of failing.

**Result:** at a 5% cache size, TrustSIEVE has **9.3% fewer misses than SIEVE on Twitter** and **8.5% fewer on Wikimedia CDN**, is better than SIEVE on all four public traces tested (95% bootstrap intervals exclude zero), and stays ahead of SIEVE even when its forecasts are deliberately corrupted.

> Course project, Department of CSE, Shiv Nadar University (November 2026).
> Ashwin Gundale and Gourav Varanasi, under the guidance of Dr. Sweta Kumari.
> Full report: [`docs/TrustSIEVE_report.pdf`](docs/TrustSIEVE_report.pdf)

---

## Contents

1. [The problem](#1-the-problem)
2. [How TrustSIEVE works](#2-how-trustsieve-works)
3. [Results](#3-results)
4. [Repository layout](#4-repository-layout)
5. [How to run](#5-how-to-run)
6. [Evaluation method](#6-evaluation-method)
7. [Limitations](#7-limitations)
8. [References](#8-references)

---

## 1. The problem

A cache (CDN, key-value store, browser) holds a small part of the data. When it is full, it must choose which object to **evict**. A better choice means more **hits** (served from cache) and fewer **misses** (fetched from slower storage) on the same hardware.

- **Simple policies** (FIFO, LRU, SIEVE) are fast and robust but ignore patterns in the data.
- **Learned policies** (e.g. PA-Cache) use ML forecasts, but **fail badly when the forecast is wrong** or when traffic patterns change (concept drift).

**TrustSIEVE uses a learned forecast only as much as the forecast has recently earned.**

## 2. How TrustSIEVE works

```mermaid
flowchart LR
    T[Request trace] --> W[Split into windows<br/>25,000 requests each]
    W --> F[6 features per object<br/>per window]
    F --> G[GRU model<br/>PyTorch]
    G --> Q[Popularity rank q]
    C[SIEVE 2-bit counter c<br/>+ ghost list] --> S
    Q --> S["Eviction score<br/>s = (1 − g)·c/3 + g·q"]
    H[Hedge trust gate<br/>5 experts, scored by AUC] -->|trust g| S
    S --> E{s below 0.2?}
    E -->|yes| X[Evict]
    E -->|no| K[Keep, move hand]
```

### 2.1 SIEVE core with extra memory
SIEVE keeps objects in a queue with a "visited" bit and a moving hand that evicts unvisited objects. TrustSIEVE replaces the single bit with a **2-bit counter** (0–3) and adds a **ghost list** that remembers recently evicted object IDs (not their data), so an object that comes back soon is protected.

### 2.2 GRU popularity forecast (PyTorch)
For every object, the GRU reads one step per window with **6 engineered features**:

| Feature | Meaning |
|---|---|
| log(1 + count) | Requests in this window |
| log(1 + cumulative) / 3 | Requests so far |
| log(size) / 8 | Object size |
| log(1 + age) / 3 | Windows since first request |
| log(1 + cumulative / (age + 1)) | Average request rate |
| log(1 + idle) / 3 | Windows since last request |

- **Architecture:** single-layer GRU, 32 hidden units, 3 output heads (next-window request count, reuse within 4 windows, reuse within 16 windows). Only **3,939 parameters**.
- **Training:** Adam (lr 0.004), cosine learning-rate decay, batch size 2,048, 12 epochs, 150,000 sampled objects, **training windows only**. 17–20 s on a Colab T4 GPU.
- **Validation AUC** (reuse within 16 windows): **0.944 on Twitter 52**, against 0.941 for a plain request count.

### 2.3 Eviction score
```
q(o) = fraction of cached objects with a lower GRU score than o   (0 to 1)
s(o) = (1 − g) · c(o)/3 + g · q(o)
evict o if s(o) < 0.2
```
With `g = 0` this is SIEVE with extra memory; with `g = 1` it is the GRU ranking alone.

### 2.4 Trust gate (online learning with Hedge)
Five "experts" use fixed trust levels `g ∈ {0, 0.25, 0.5, 0.75, 1}`. After every window, each expert's ranking of the cached objects is scored by **AUC** against what was actually requested. The **Hedge** algorithm shifts weight towards the experts that ranked best, and the cache uses the weighted average trust:

```
loss_k  = 1 − AUC_k + λ · g_k               (λ = 0.04: small cost for trusting the GRU)
weight_k ← weight_k · exp(−η · loss_k)      (η = 10), plus a 2% fixed share
g       = Σ weight_k · g_k
```

If the forecast becomes wrong, its AUC drops, weight moves to `g = 0`, and the cache behaves like SIEVE again within a few windows.

## 3. Results

All numbers are from the **test segment (last 60%)** of each trace, 10 million requests per trace, read directly from `results/*/results_table.csv`.

### 3.1 Main result: 5% cache (object miss ratio, lower is better)

| Trace | SIEVE | S3-FIFO | PA-Cache* | **TrustSIEVE** | Fewer misses than SIEVE | Belady (optimal) |
|---|---|---|---|---|---|---|
| Twitter cluster 52 | 0.1515 | 0.1413 | 0.1504 | **0.1374** | **9.3%** | 0.1079 |
| Wikimedia CDN 2019 | 0.5153 | 0.4719 | 0.6054 | **0.4714** | **8.5%** | 0.3499 |
| Twitter cluster 17 | 0.1688 | 0.1655 | 0.1661 | **0.1643** | **2.6%** | 0.1125 |
| Meta CDN | 0.3801 | 0.3747 | 0.3725 | **0.3720** | **2.1%** | 0.3152 |

\* PA-Cache is our re-implementation of the idea (GRU forecast, evict the least popular object), not the authors' code.

- TrustSIEVE has the **lowest miss ratio of all practical policies on all four traces** (Belady is the theoretical optimum that knows the future).
- The learned **PA-Cache baseline is 17.5% worse than SIEVE on Wikimedia**, showing how a pure ML policy fails when its forecast is weak. TrustSIEVE's gate prevents this.

### 3.2 All cache sizes: fewer misses than SIEVE (%)

| Trace | 1% | 5% | 10% |
|---|---|---|---|
| Twitter cluster 52 | +12.3 | +9.3 | +7.0 |
| Wikimedia CDN 2019 | +3.6 | +8.5 | +8.0 |
| Twitter cluster 17 | +0.4 | +2.6 | +3.6 |
| Meta CDN | +3.2 | +2.1 | +2.4 |

### 3.3 Ablation at 5% cache: where does the gain come from?
(From the project report, Table 7.3.)


| Variant | Twitter 52 | Wikimedia |
|---|---|---|
| Counter + ghost list only (no forecast) | +2.0% | +7.3% |
| Cumulative count instead of GRU | +6.6% | +7.3% |
| Fixed blend, g = 0.5 | +7.5% | +0.8% |
| GRU rank only, g = 1 | +8.3% | **−4.3%** |
| **TrustSIEVE (learned trust gate)** | **+9.3%** | **+8.5%** |

On Wikimedia the GRU alone is worse than SIEVE, yet the gated policy is the best variant: the gate keeps a weak forecast harmless.

### 3.4 Drift test: what if the model goes wrong?
Halfway through the test segment the GRU's forecasts are inverted (numbers from the project report, Table 7.4). The **GRU-only policy loses up to 196%** (Twitter 17), while **TrustSIEVE stays better than SIEVE** (+2.2% on Twitter 17, +0.5% on Meta CDN).

| Drift test (Twitter 52) | Trust gate over time (Twitter 52) |
|---|---|
| ![Drift test](results/twitter52/chart_drift_test.png) | ![Trust gate](results/twitter52/chart_trust_gate.png) |

![Gain over SIEVE](results/twitter52/chart_gain_vs_sieve.png)

## 4. Repository layout

```
├── trustsieve/                   Python package
│   ├── convert.py                convert a raw trace (.csv.zst / oracleGeneral) to a compact binary
│   ├── data.py                   windowing and per-object feature extraction
│   ├── model.py                  GRU model, training loop, forecast-quality metrics (PyTorch)
│   ├── train.py                  CLI: train the GRU on the training segment
│   ├── tables.py                 per-window prediction tables used by the cache
│   ├── plugin.py                 TrustSIEVE + PA-Cache as libCacheSim plugins, trust gate
│   ├── experiments.py            policy list and experiment settings
│   ├── run.py                    CLI: run all policies, ablations and the drift test
│   ├── analysis.py               result tables, bootstrap confidence intervals
│   ├── report.py                 PDF / XLSX / CSV / chart report of one run
│   └── sievepaper.py             cross-dataset comparison chart
├── notebooks/
│   └── trustsieve_colab.ipynb    end-to-end Colab notebook (train + evaluate + save)
├── results/                      saved runs, one folder per trace
│   └── <trace>/                  results_table.csv/.xlsx, charts, train_meta.json,
│                                 gru_weights.npz, full results JSON, report.pdf
├── docs/TrustSIEVE_report.pdf    project report
├── fetch_trace_head.py           download only the first N MB of a large public trace
├── trustsieve_colab_pack.zip     the package zipped for uploading to Colab
└── requirements.txt
```

## 5. How to run

`libCacheSim` has no Windows build, so experiments run on **Linux, WSL2 or Google Colab**. A GPU helps training but is optional.

### Option A: Google Colab (easiest)
1. Open `notebooks/trustsieve_colab.ipynb` in Colab and set *Runtime → Change runtime type → T4 GPU*.
2. Run the cells in order. When asked, upload `trustsieve_colab_pack.zip` from this repo.
3. Set `DATASET` to `twitter`, `wiki`, `metacdn`, `metakv`, `tencent`, `twitter17` or `small`, and run. A run takes about 15–20 minutes and saves a report to Google Drive.

### Option B: Linux / WSL2
```bash
git clone https://github.com/Aish7385/TrustSIEVE-A-Trust-Gated-GRU-Guided-SIEVE-Cache-Replacement-Policy.git trustsieve-repo
cd trustsieve-repo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install torch libcachesim

# 1. Get a trace (Twitter cluster 52, 10M requests)
mkdir -p data
wget -O data/trace.csv.zst https://raw.githubusercontent.com/1a1a11a/libCacheSim/develop/data/twitter_cluster52_10m.csv.zst
python -m trustsieve.convert data/trace.csv.zst data/trace.bin

# 2. Train the GRU on the first 30% of the trace
python -m trustsieve.train --trace data/trace.bin --out runs/twitter --window 25000 --hidden 32 --epochs 12

# 3. Run SIEVE, S3-FIFO, FIFO, Belady, PA-Cache and TrustSIEVE at 1%, 5%, 10% cache sizes
python -m trustsieve.run --trace data/trace.bin --run-dir runs/twitter --out results/trustsieve_twitter.json \
       --window 25000 --sizes 0.01,0.05,0.10 --native Sieve,S3FIFO,Belady,FIFO
```

For other traces, download the head of the file first, e.g. Wikimedia (300 MB):
```bash
python fetch_trace_head.py --mb 300 --out data/wiki.oracleGeneral.zst
```

Useful options: `--max-requests N` to limit the trace length, `--skip-forecast` for traces with millions of objects (saves memory), `--device cpu|cuda`.

### Look at saved results without running anything
Every run in `results/` already contains `results_table.csv`, all charts and a `report.pdf`.

## 6. Evaluation method

- **Causal split, no data leakage:** each trace is split in time order: the **first 30% trains** the GRU, the **next 10% tunes** settings, and **only the last 60% is reported**. Shuffling would let the model see the future.
- **Cache sizes:** 1%, 5% and 10% of the trace footprint (total bytes of all distinct objects).
- **Metrics:** object and byte miss ratio, hit ratio, % fewer misses than SIEVE, simulator wall-clock time. Forecast quality is measured with **AUC** and Spearman rank correlation.
- **Uncertainty:** 95% paired **block bootstrap** confidence intervals over windows.
- **Baselines:** SIEVE, S3-FIFO, FIFO (the SIEVE paper's reference), Belady (offline optimum) and a PA-Cache-style learned policy.
- **Ablations** isolate the counter/ghost list, the forecast and the gate; the **drift test** replaces forecasts with noise or inverted values mid-trace.

## 7. Limitations

- On Twitter 52 the GRU is only slightly better than a plain request count (AUC 0.944 vs 0.941); on Wikimedia it is worse, and most of the gain there comes from the counter and ghost list.
- Gains on Twitter 17 and Meta CDN are small (2–3%).
- TrustSIEVE runs as a Python plugin, so it is **20–46× slower in the simulator** than the compiled SIEVE. A C implementation would be needed for production.
- One trace per dataset (the first 10 million requests), so results show behaviour on these workload types, not averages over many traces as in the SIEVE paper.

## 8. References

1. Y. Zhang, J. Yang, Y. Yue, Y. Vigfusson and K. V. Rashmi, *SIEVE is simpler than LRU: An efficient turn-key eviction algorithm for web caches*, NSDI 2024.
2. J. Yang, Y. Zhang, Z. Qiu, Y. Yue and R. Vinayak, *FIFO queues are all you need for cache eviction* (S3-FIFO), SOSP 2023.
3. Q. Fan et al., *PA-Cache: Evolving learning-based popularity-aware content caching in edge networks*, IEEE Trans. Netw. Service Manag., 2021.
4. Y. Freund and R. E. Schapire, *A decision-theoretic generalization of on-line learning and an application to boosting* (Hedge), J. Comput. Syst. Sci., 1997.
5. K. Cho et al., *Learning phrase representations using RNN encoder–decoder for statistical machine translation* (GRU), EMNLP 2014.
6. J. Yang et al., [libCacheSim](https://github.com/1a1a11a/libCacheSim): a high-performance cache simulator.

The full reference list is in the [project report](docs/TrustSIEVE_report.pdf).
