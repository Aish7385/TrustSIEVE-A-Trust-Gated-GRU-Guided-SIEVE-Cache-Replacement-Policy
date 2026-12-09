"""Convert traces to libCacheSim's oracleGeneral binary (u4 time, u8 id, u4 size, i8 next-access vtime).

    python -m trustsieve.convert twitter_cluster52_10m.csv.zst data/twitter10m.oracleGeneral.bin
    python -m trustsieve.convert wiki_2019u_head.oracleGeneral.zst data/wiki.oracleGeneral.bin --max-requests 10000000
"""
from __future__ import annotations
import argparse, io
import numpy as np
from .data import REC


def _read_zst(path, want_bytes=None) -> bytes:
    import zstandard
    buf = bytearray()
    with open(path, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as r:
        while want_bytes is None or len(buf) < want_bytes:
            chunk = r.read(1 << 24)
            if not chunk:
                break
            buf += chunk
    return bytes(buf)          # a truncated download simply ends early


def convert(src: str, dst: str, max_requests: int | None = None) -> int:
    name = src.lower()
    if ".csv" in name:                                   # libCacheSim text: time, id, size, next_access_vtime
        import pandas as pd
        raw = _read_zst(src) if name.endswith(".zst") else open(src, "rb").read()
        df = pd.read_csv(io.BytesIO(raw), comment="#", header=None, nrows=max_requests,
                         dtype={0: "int64", 1: "uint64", 2: "int64", 3: "int64"}, skipinitialspace=True)
        a = np.zeros(len(df), dtype=REC)
        a["t"] = df[0].to_numpy(); a["id"] = df[1].to_numpy(); a["size"] = df[2].to_numpy(); a["next"] = df[3].to_numpy()
    else:                                                # oracleGeneral binary (optionally zstd-compressed, optionally cut short)
        want = None if max_requests is None else max_requests * REC.itemsize
        raw = _read_zst(src, want) if name.endswith(".zst") else open(src, "rb").read(want or -1)
        raw = raw[: (len(raw) // REC.itemsize) * REC.itemsize]
        a = np.frombuffer(raw, dtype=REC)
        if max_requests:
            a = a[:max_requests]
    a = a[a["size"] > 0]
    a.tofile(dst)
    return len(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--max-requests", type=int, default=None)
    a = ap.parse_args()
    print(f"wrote {convert(a.src, a.dst, a.max_requests):,} requests -> {a.dst}")
