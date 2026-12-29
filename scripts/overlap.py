"""Label-overlap diagnostic: for every family, the fraction of its (de-duplicated) flows whose exact
feature vector also occurs with a different family label, and with the benign label. Run:
  PYTHONPATH=src python3 scripts/overlap.py <ds> <out_json>"""
import json, sys
import pandas as pd
sys.path.insert(0, "src")
from owids import data as D

ds, out = sys.argv[1], sys.argv[2]
df = D.load(ds)
feats, _ = D.schema(ds)
key = pd.util.hash_pandas_object(df[feats], index=False)
fam = df["family"]
nfam = pd.DataFrame({"k": key, "f": fam}).groupby("k")["f"].nunique()
benign_keys = set(key[fam == "Benign"])
res = {}
for f in sorted(fam.unique()):
    k = key[fam == f]
    res[f] = {"n": int(len(k)), "shared_with_other_family": float((nfam.loc[k].to_numpy() > 1).mean()),
              "shared_with_benign": float(k.isin(benign_keys).mean()) if f != "Benign" else None}
json.dump({"dataset": ds, "families": res}, open(out, "w"), indent=1)
print(json.dumps(res))
