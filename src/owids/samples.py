"""Small real-data sample dumps used for the data figure (per-family feature quantiles + random rows)."""
import os

import numpy as np
import pandas as pd

from . import data as D


def dump_samples(df: pd.DataFrame, ds: str, out: str, n_per=400, seed=0):
    feats, cats = D.schema(ds)
    rng = np.random.default_rng(seed)
    rows = []
    for f, g in df.groupby("family"):
        idx = rng.choice(len(g), min(n_per, len(g)), replace=False)
        rows.append(g.iloc[idx])
    cols = feats + ["family", "label"] + [c for c in ("day", "ts") if c in df]
    pd.concat(rows)[cols].to_csv(os.path.join(out, f"{ds}_samples.csv.gz"), index=False)
    num = [f for f in feats if f not in cats]
    q = df.groupby("family")[num].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    q.to_csv(os.path.join(out, f"{ds}_family_quantiles.csv"))
    if "ts" in df:
        t = df.copy()
        t["hour"] = t["ts"].dt.floor("15min")
        t.groupby(["hour", "family"]).size().rename("n").reset_index().to_csv(
            os.path.join(out, f"{ds}_timeline.csv"), index=False)
