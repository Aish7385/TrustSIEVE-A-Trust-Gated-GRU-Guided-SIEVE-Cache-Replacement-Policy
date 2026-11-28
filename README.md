# TrustSIEVE

SIEVE (NSDI'24) cache replacement guided by a per-object GRU popularity forecast, with a learned **trust gate** that lowers the GRU's weight when its forecasts stop matching reality. Run on libCacheSim.

Full description, results, ablations, drift test and limits: **[TRUSTSIEVE.md](TRUSTSIEVE.md)**.

## See the results (Windows)

Double-click `run_app.bat` (or `python -m streamlit run app.py`). It reads `results/trustsieve/*.json`.

## Train and run (WSL / Linux / Colab)

libCacheSim has no Windows build, so training and experiments run in WSL2, Linux or Google Colab:

```bash
pip install libcachesim torch zstandard scipy pandas
python -m trustsieve.convert twitter_cluster52_10m.csv.zst data/trace.bin
python -m trustsieve.train --trace data/trace.bin --out runs/twitter
python -m trustsieve.run   --trace data/trace.bin --run-dir runs/twitter --out results/trustsieve/twitter.json
```
Copy the JSON into `results/trustsieve/` on Windows and restart the dashboard. For Colab, use `notebooks/trustsieve_colab.ipynb`.

## Layout

```
trustsieve/   data, GRU model, prediction tables, libCacheSim plugin, experiments, dashboard
notebooks/    Colab notebook
tests/        test_trustsieve.py
results/      saved runs (JSON) and trained GRU weights
fetch_trace_head.py   downloads the head of the Wikimedia trace
```

Tests: `python -m pytest -q` (the libCacheSim tests are skipped where libcachesim is not installed).

## Datasets, cache sizes and the SIEVE-paper comparison

* Cache size = a fraction (1%, 5%, 10%) of the trace **footprint**: the total bytes of all distinct objects in the whole trace.
* Colab `DATASET` options: `twitter`, `wiki`, `metacdn`, `metakv`, `tencent` (public datasets of the SIEVE paper, NSDI'24), plus `small` (MSR web_2, first 2M requests) and `twitter17` (extra checks).
* FIFO is run as well, because the SIEVE paper reports gains relative to FIFO.
* After running several datasets, notebook section 10 (or `python -m trustsieve.sievepaper out_dir results_*.json`) writes `sieve_paper_comparison.png` and `.csv`: miss-ratio reduction vs FIFO for SIEVE, S3-FIFO and TrustSIEVE, and TrustSIEVE vs SIEVE with 95% intervals, per dataset and cache size.
