"""Diagnostic: per-component novelty AUROC of later-day attack families vs later-day benign,
for a model trained on the first two days (CIC-IDS2017)."""
import sys, numpy as np, pandas as pd
import functools, builtins; print = functools.partial(builtins.print, flush=True)
sys.path.insert(0, "src")
from sklearn.metrics import roc_auc_score
from owids import data as D
from owids.models import Preprocessor, tree_matrix, KNNScorer, energy_score, msp_score
import lightgbm as lgb
ds = sys.argv[1] if len(sys.argv) > 1 else "cic2017"
df = D.load(ds); feats, cats = D.schema(ds)
rng = np.random.default_rng(0)
keep = np.zeros(len(df), bool); fam = df.family.to_numpy()
for f in np.unique(fam):
    idx = np.flatnonzero(fam == f); keep[rng.choice(idx, min(150000 if f == "Benign" else 8000, len(idx)), replace=False)] = True
s = df[keep].reset_index(drop=True)
init = (s.day < 2).to_numpy()
pp = Preprocessor(feats, cats).fit(s[init]); Xp = pp.transform(s); Xt, _ = tree_matrix(s, feats, cats)
y = s.family.to_numpy(); cl = np.array(sorted(set(y[init]))); yi = np.searchsorted(cl, y[init])
m = lgb.LGBMClassifier(n_estimators=150, num_leaves=31, class_weight="balanced", min_child_samples=3, verbose=-1, n_jobs=16).fit(Xt[init], yi)
L = m.predict(Xt, raw_score=True); L = np.column_stack([-L / 2, L / 2]) if L.ndim == 1 else L
knn = KNNScorer(k=10, max_ref=20000).fit(Xp[init], yi)
later = ~init
sc = {"energy": energy_score(L[later]), "msp": msp_score(L[later]), "knn_in": knn.score(Xp[later])}
yl = y[later]
print("init families", cl, "n_init", init.sum())
for f in np.unique(yl):
    if f == "Benign": continue
    msk = (yl == f) | (yl == "Benign"); lab = (yl[msk] == f)
    print(f, int(lab.sum()), {k: round(roc_auc_score(lab, v[msk]), 3) for k, v in sc.items()},
          "pred_benign", round(float((L[later][yl == f].argmax(1) == list(cl).index("Benign")).mean()), 3))
# features with identical values: fraction of later attack rows that have an exact duplicate (features) in init benign
from owids.stream import Learner
Lidx = np.flatnonzero(init); r2 = np.random.default_rng(1)
is_cal = r2.random(len(Lidx)) < 0.3
lr = Learner(0).fit(Xt[Lidx], Xp[Lidx], y[Lidx], is_cal, r2)
raw = lr._raw_scores(Xt[later], Xp[later]); comb = lr.score(Xt[later], Xp[later]); p, _ = lr.pvalues(Xt[later], Xp[later])
print("cal groups", np.unique(lr.cal_group, return_counts=True), "cal score quantiles", np.quantile(lr.cal_score, [.5, .9, .95, .99]))
for f in np.unique(yl):
    if f == "Benign": continue
    msk = (yl == f) | (yl == "Benign"); lab = (yl[msk] == f)
    print("LEARNER", f, "raw0", round(roc_auc_score(lab, raw[msk, 0]), 3), "raw1", round(roc_auc_score(lab, raw[msk, 1]), 3),
          "comb", round(roc_auc_score(lab, comb[msk]), 3), "flag", round(float((p[yl == f] <= .05).mean()), 3), "benign flag", round(float((p[yl == "Benign"] <= .05).mean()), 3))
print("comb quantiles unseen", np.quantile(comb[yl == "DoS"], [.1, .5, .9]), "benign", np.quantile(comb[yl == "Benign"], [.1, .5, .9]))
