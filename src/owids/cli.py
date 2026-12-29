"""Job dispatcher.  Jobs:
  lofo:<ds>:<seeds>[:k[:max_combos]]   e.g. lofo:cic2017:0,1,2,3,4  or lofo:unsw:0,1,2,3,4:2:12
  stream:<ds>:<seeds>
  data:<ds>                            (build the cached parquet and a data summary)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import traceback

import numpy as np


def families(df, k):
    fams = sorted(f for f in df["family"].unique() if f != "Benign")
    return fams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--out", default=os.environ.get("OUT", "outputs"))
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    parts = a.job.split(":")
    kind, ds = parts[0], parts[1]
    from . import data as D
    if kind == "data":
        df = D.load(ds)
        os.makedirs(os.path.join(a.out, "data"), exist_ok=True)
        summ = {"rows": len(df), "families": df["family"].value_counts().to_dict(),
                "labels": df["label"].value_counts().to_dict(), "attrs": {k: v for k, v in df.attrs.items()}}
        if "day" in df:
            summ["family_by_day"] = df.groupby(["day", "family"]).size().unstack(fill_value=0).to_dict()
        json.dump(summ, open(os.path.join(a.out, "data", f"{ds}_summary.json"), "w"), indent=1, default=str)
        from .samples import dump_samples
        dump_samples(df, ds, os.path.join(a.out, "data"))
        return
    seeds = [int(s) for s in parts[2].split(",")]
    if kind == "lofo":
        from .lofo import run, _load
        k = int(parts[3]) if len(parts) > 3 else 1
        df = _load(ds)
        fams = families(df, k)
        combos = list(itertools.combinations(fams, k))
        if len(parts) > 4 and len(combos) > int(parts[4]):
            rng = np.random.default_rng(12345)
            combos = [combos[i] for i in sorted(rng.choice(len(combos), int(parts[4]), replace=False))]
        print(f"[cli] {ds} k={k} families={fams} combos={len(combos)} seeds={seeds}", flush=True)
        for s in seeds:
            for c in combos:
                f = os.path.join(a.out, "lofo", ds, f"k{k}", f"{'+'.join(c)}_s{s}.json")
                if os.path.exists(f):
                    continue
                try:
                    run(ds, c, s, a.out, save_npz=(s == 0 and k == 1), fast=a.fast)
                except Exception:
                    traceback.print_exc()
    elif kind == "stream":
        par = int(os.environ.get("STREAM_PARALLEL", "1"))
        if par > 1 and len(seeds) > 1:
            # one process per seed, threads split between them (the per-window refits are small and
            # do not scale across many threads)
            import subprocess, sys
            D.load(ds)                       # download and cache once before the workers start
            tot = int(os.environ.get("NTHREADS", len(os.sched_getaffinity(0))))
            nt = max(1, tot // min(par, len(seeds)))
            procs = []
            for s in seeds:
                env = dict(os.environ, NTHREADS=str(nt), OMP_NUM_THREADS=str(nt), STREAM_PARALLEL="1")
                cmd = [sys.executable, "-m", "owids.cli", f"stream:{ds}:{s}", "--out", a.out] + (["--fast"] if a.fast else [])
                procs.append(subprocess.Popen(cmd, env=env))
                while sum(p.poll() is None for p in procs) >= par:
                    import time; time.sleep(5)
            for p in procs:
                p.wait()
        else:
            from .stream import run_stream
            for s in seeds:
                run_stream(ds, s, a.out, fast=a.fast)


if __name__ == "__main__":
    main()
