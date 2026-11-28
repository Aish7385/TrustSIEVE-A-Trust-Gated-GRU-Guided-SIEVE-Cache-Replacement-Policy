#!/usr/bin/env python3
"""Download only the first N MB of a huge trace file (default: Wikimedia 2019 upload CDN trace).

The full file is 25 GB, but this simulator only needs the first few million requests, and the
loader reads a truncated .zst prefix without errors. Works even if the server ignores Range requests,
because the download stops after N MB either way.

  python fetch_trace_head.py                      # first 100 MB -> data/wiki_2019u_head.oracleGeneral.zst
  python fetch_trace_head.py --mb 300 --out data/more.oracleGeneral.zst
"""
import argparse
import sys
import urllib.request
from pathlib import Path

URL = "https://ftp.pdl.cmu.edu/pub/datasets/twemcacheWorkload/cacheDatasets/wiki/wiki_2019u.oracleGeneral.zst"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--mb", type=int, default=100, help="how many MB from the start of the file")
    ap.add_argument("--out", default="data/wiki_2019u_head.oracleGeneral.zst")
    a = ap.parse_args()
    want = a.mb * 1_000_000
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(a.url, headers={"Range": f"bytes=0-{want - 1}"})
    got = 0
    with urllib.request.urlopen(req, timeout=60) as r, open(out, "wb") as f:
        while got < want:
            chunk = r.read(min(1 << 20, want - got))
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            print(f"\r{got / 1e6:6.1f} / {a.mb} MB", end="", flush=True)
    print(f"\nsaved {out} ({got / 1e6:.1f} MB)")
    if got < 1_000_000:
        sys.exit("downloaded almost nothing: check the URL")


if __name__ == "__main__":
    main()
