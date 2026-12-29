"""Drift-adaptive learning over a temporal flow stream (Algorithm 4).

The labelled pool starts with the first INIT_DAYS days. The rest of the stream is processed in
windows of W flows in timestamp order. In every window the current model is evaluated first
(prequential), then a labelling strategy spends a budget of B labels in that window, and the model
and its conformal calibration are refitted on the enlarged labelled pool.
Strategies: static (no update), random, uncertainty (lowest max-probability), conformal (ours:
cluster the conformally flagged flows, query cluster representatives), conformal+prop (ours, plus
propagation of a cluster's label to its flagged members when the queried labels agree), full (all
labels of the window; upper reference).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from . import data as D
from .conformal import ECDFCombiner, mondrian_pvalues
from .models import KNNScorer, Preprocessor, energy_score, softmax, tree_matrix

STREAM_SCORES = os.environ.get("STREAM_SCORES", "lgb_energy,knn_in").split(",")
STRATEGIES = ["static", "random", "uncertainty", "conformal", "conformal_prop", "full"]


class Learner:
    def __init__(self, seed, n_estimators=150):
        self.seed, self.n_estimators = seed, n_estimators

    def fit(self, Xt, Xp, y, is_cal, rng, benign_cap=30_000):
        import lightgbm as lgb
        from .models import NTHREADS
        tr = np.flatnonzero(~is_cal)
        ben = tr[y[tr] == "Benign"]
        if len(ben) > benign_cap:
            tr = np.setdiff1d(tr, rng.choice(ben, len(ben) - benign_cap, replace=False))
        self.classes = np.array(sorted(set(y[tr])))
        ci = {c: i for i, c in enumerate(self.classes)}
        yt = np.array([ci[c] for c in y[tr]])
        self.m = lgb.LGBMClassifier(objective="multiclass" if len(self.classes) > 2 else "binary",
                                    n_estimators=self.n_estimators, learning_rate=0.1, num_leaves=31,
                                    min_child_samples=3, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                    reg_lambda=1.0, class_weight="balanced", random_state=self.seed,
                                    n_jobs=NTHREADS, verbose=-1)
        self.m.fit(Xt[tr], yt)
        self.knn = KNNScorer(k=10, max_ref=20_000, seed=self.seed).fit(Xp[tr], yt)
        # the calibration pool is split in two: half A fits the ECDF combiner, half B calibrates
        # the conformal p-values (the combiner is then fixed before calibration; validity holds)
        cal = np.flatnonzero(is_cal)
        half = rng.random(len(cal)) < 0.5
        A, Bc = cal[half], cal[~half]
        if len(A) < 50:
            A = Bc
        self.comb = ECDFCombiner(os.environ.get("STREAM_COMBINE", "max")).fit(self._raw_scores(Xt[A], Xp[A]))
        self.cal_score = self.score(Xt[Bc], Xp[Bc])
        self.cal_group = self.predict(Xt[Bc])
        return self

    def logits(self, Xt):
        L = self.m.predict(Xt, raw_score=True)
        if L.ndim == 1:
            # binary LightGBM returns one log-odds value; use symmetric class logits [-L/2, L/2]
            # (same softmax and argmax as [0, L], but an energy that is low for confident
            # predictions of either class; with [0, L] every confident benign flow would receive
            # the maximal energy and saturate the combiner)
            L = np.column_stack([-L / 2, L / 2])
        return L

    def predict(self, Xt):
        return self.classes[self.logits(Xt).argmax(1)]

    def _raw_scores(self, Xt, Xp):
        cols = {"lgb_energy": lambda: energy_score(self.logits(Xt)), "knn_in": lambda: self.knn.score(Xp)}
        return np.column_stack([cols[c]() for c in STREAM_SCORES])

    def score(self, Xt, Xp):
        return self.comb.transform(self._raw_scores(Xt, Xp))

    def pvalues(self, Xt, Xp):
        s = self.score(Xt, Xp)
        g = self.predict(Xt)
        return mondrian_pvalues(self.cal_score, self.cal_group, s, g, min_group=30)[0], s


def _kmeans_select(Z, budget, rng, seed):
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    k = int(min(max(2, budget // 4), len(Z)))
    with threadpool_limits(1):          # small problem; OpenMP threads only add contention here
        km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(Z)
    lab = km.labels_
    per = np.full(k, budget // k)
    per[: budget - per.sum()] += 1
    chosen = []
    for c in range(k):
        m = np.flatnonzero(lab == c)
        d = ((Z[m] - km.cluster_centers_[c]) ** 2).sum(1)
        n = min(per[c], len(m))
        # half nearest to the centroid, half random within the cluster
        near = m[np.argsort(d)[: max(1, n // 2)]]
        rest = np.setdiff1d(m, near)
        rnd = rng.choice(rest, min(n - len(near), len(rest)), replace=False) if len(rest) else np.array([], int)
        chosen.append(np.r_[near, rnd])
    return np.concatenate(chosen).astype(int), lab


def run_stream(ds, seed, out, fast=False, W=2000, B=20, alpha=0.05, init_days=2, benign_total=150_000,
               attack_cap=8000, cal_frac=0.3):
    t0 = time.time()
    rng0 = np.random.default_rng(seed)
    df = D.load(ds)
    feats, cats = D.schema(ds)
    if fast:
        W, B, benign_total, attack_cap = 400, 10, 6000, 600
    # seeded uniform subsampling that keeps temporal order
    keep = np.zeros(len(df), bool)
    fam = df["family"].to_numpy()
    for f in np.unique(fam):
        idx = np.flatnonzero(fam == f)
        cap = benign_total if f == "Benign" else attack_cap
        keep[rng0.choice(idx, min(cap, len(idx)), replace=False)] = True
    s = df[keep].sort_values(["day", "ts"], kind="stable").reset_index(drop=True)
    y = s["family"].to_numpy()
    init = (s["day"] < init_days).to_numpy()
    pp = Preprocessor(feats, cats).fit(s[init])
    Xp = pp.transform(s)
    Xt, _ = tree_matrix(s, feats, cats)
    I0 = np.flatnonzero(init)
    St = np.flatnonzero(~init)
    windows = [St[i:i + W] for i in range(0, len(St), W)]
    first_seen = {}
    for wi, w in enumerate(windows):
        for f in np.unique(y[w]):
            first_seen.setdefault(f, wi)
    meta = {"dataset": ds, "seed": seed, "scores": STREAM_SCORES, "combine": os.environ.get("STREAM_COMBINE", "max"), "commit": os.environ.get("GIT_COMMIT"), "W": W, "B": B, "alpha": alpha, "n_init": int(len(I0)),
            "n_stream": int(len(St)), "n_windows": len(windows), "init_families": sorted(set(y[I0])),
            "stream_counts": pd.Series(y[St]).value_counts().to_dict(),
            "first_window": {k: int(v) for k, v in first_seen.items()},
            "window_day": [int(s.loc[w[0], "day"]) for w in windows],
            "window_t0": [str(s.loc[w[0], "ts"]) for w in windows]}
    summary = {}
    od = os.path.join(out, "stream", ds)
    os.makedirs(od, exist_ok=True)
    for strat in STRATEGIES:
        ts = time.time()
        rng = np.random.default_rng(seed * 100 + STRATEGIES.index(strat))
        L = list(I0)
        Ly = list(y[I0])                       # labels used for training (true labels or propagated)
        Lcal = list(rng.random(len(I0)) < cal_frac)
        n_pseudo, n_pseudo_wrong = 0, 0
        lab_used = 0
        model = Learner(seed).fit(Xt[L], Xp[L], np.array(Ly), np.array(Lcal), rng)
        rows = []
        for wi, w in enumerate(windows):
            p, sc = model.pvalues(Xt[w], Xp[w])
            pr = model.predict(Xt[w])
            yw = y[w]
            flag = p <= alpha
            att, ben = yw != "Benign", yw == "Benign"
            unseen = ~np.isin(yw, model.classes)
            present = np.unique(yw)
            r = {"window": wi, "day": meta["window_day"][wi], "n": len(w), "labels_used": lab_used,
                 "n_classes_model": len(model.classes),
                 "macro_f1": float(f1_score(yw, pr, labels=present, average="macro", zero_division=0)),
                 "attack_recall_closed": float((pr[att] != "Benign").mean()) if att.any() else np.nan,
                 "attack_recall_open": float(((pr != "Benign") | flag)[att].mean()) if att.any() else np.nan,
                 "benign_far_closed": float((pr[ben] != "Benign").mean()) if ben.any() else np.nan,
                 "benign_far_open": float(((pr != "Benign") | flag)[ben].mean()) if ben.any() else np.nan,
                 "benign_flag_rate": float(flag[ben].mean()) if ben.any() else np.nan,
                 "n_unseen": int(unseen.sum()),
                 "unseen_flag_rate": float(flag[unseen].mean()) if unseen.any() else np.nan,
                 "unseen_alarm_open": float(((pr != "Benign") | flag)[unseen].mean()) if unseen.any() else np.nan,
                 "n_flagged": int(flag.sum()),
                 "unseen_auroc": float(roc_auc_score(unseen, sc)) if 0 < unseen.sum() < len(w) else np.nan}
            for f in present:
                m = yw == f
                r[f"recall_{f}"] = float((pr[m] == f).mean())
                r[f"n_{f}"] = int(m.sum())
            rows.append(r)
            if strat == "static":
                continue
            # ---- query selection
            if strat == "full":
                q = np.arange(len(w))
            elif strat == "random":
                q = rng.choice(len(w), B, replace=False)
            elif strat == "uncertainty":
                q = np.argsort(softmax(model.logits(Xt[w])).max(1))[:B]
            else:
                cand = np.flatnonzero(flag)
                clab = None
                if len(cand) >= B:
                    qi, clab = _kmeans_select(Xp[w][cand], B, rng, seed)
                    q = cand[qi]
                else:
                    unc = np.argsort(softmax(model.logits(Xt[w])).max(1))
                    cs = set(int(c) for c in cand)
                    q = np.r_[cand, [u for u in unc if int(u) not in cs][: B - len(cand)]].astype(int)
            q = np.unique(q)
            lab_used += len(q)
            newL, newY = list(w[q]), list(y[w[q]])        # oracle labels for queried flows
            # ---- label propagation inside agreeing clusters (ours + prop): the cluster's majority
            # queried label is assigned to its unqueried flagged members (errors are counted)
            if strat == "conformal_prop" and clab is not None:
                cand = np.flatnonzero(flag)
                qs = set(int(v) for v in q)
                for c in np.unique(clab):
                    members = cand[clab == c]
                    ql = [y[w[m]] for m in members if int(m) in qs]
                    if len(ql) >= 3:
                        v, n = np.unique(ql, return_counts=True)
                        if n.max() / len(ql) >= 0.8:
                            maj = v[n.argmax()]
                            for m in members:
                                if int(m) not in qs:
                                    newL.append(int(w[m])); newY.append(maj)
                                    n_pseudo += 1; n_pseudo_wrong += int(y[w[m]] != maj)
            nq = len(q)
            for j, (i, yi) in enumerate(zip(newL, newY)):
                L.append(int(i)); Ly.append(yi)
                # propagated (pseudo) labels are used for training only, never for calibration
                Lcal.append(bool(rng.random() < cal_frac) if j < nq else False)
            La, Lc, LY = np.array(L), np.array(Lcal), np.array(Ly)
            # every class needs at least 2 training (non-calibration) points
            for f in np.unique(LY):
                m = np.flatnonzero(LY == f)
                if (~Lc[m]).sum() < 2:
                    Lc[m[:2]] = False
            Lcal = list(Lc)
            model = Learner(seed).fit(Xt[La], Xp[La], LY, Lc, rng)
        dfw = pd.DataFrame(rows)
        dfw.to_csv(os.path.join(od, f"{strat}_s{seed}.csv"), index=False)
        delay = {}
        for f, w0 in first_seen.items():
            if f in meta["init_families"]:
                continue
            col = f"recall_{f}"
            ok = dfw[(dfw["window"] >= w0) & (dfw[col] >= 0.5)] if col in dfw else dfw.iloc[0:0]
            delay[f] = int(ok["window"].iloc[0] - w0) if len(ok) else None
        summary[strat] = {"labels_used": int(lab_used), "pseudo_labels": n_pseudo, "pseudo_wrong": n_pseudo_wrong,
                          "mean_macro_f1": float(dfw["macro_f1"].mean()),
                          "mean_attack_recall_open": float(dfw["attack_recall_open"].mean()),
                          "mean_attack_recall_closed": float(dfw["attack_recall_closed"].mean()),
                          "mean_benign_far_open": float(dfw["benign_far_open"].mean()),
                          "mean_benign_far_closed": float(dfw["benign_far_closed"].mean()),
                          "mean_benign_flag_rate": float(dfw["benign_flag_rate"].mean()),
                          "mean_unseen_flag_rate": float(dfw["unseen_flag_rate"].mean()),
                          "detection_delay_windows": delay, "seconds": time.time() - ts}
        print(f"[stream] {ds} s{seed} {strat}: {json.dumps({k: v for k, v in summary[strat].items() if k != 'detection_delay_windows'})} delay={delay}", flush=True)
    meta["summary"] = summary
    meta["seconds"] = time.time() - t0
    with open(os.path.join(od, f"summary_s{seed}.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    return meta
