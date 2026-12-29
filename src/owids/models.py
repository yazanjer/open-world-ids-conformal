"""Closed-set classifiers (LightGBM, MLP) and novelty scorers (autoencoder, kNN, Isolation Forest).

All transforms are fitted on training data only."""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# os.cpu_count() reports the host cores on shared machines; the affinity mask gives the cores we own
NTHREADS = int(os.environ.get("NTHREADS", len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 4))
torch.set_num_threads(NTHREADS)


class Preprocessor:
    """Signed log1p on numeric features, then standardisation; one-hot (top 20 levels) for categoricals."""

    def __init__(self, feats, cats):
        self.feats, self.cats = feats, cats
        self.num = [f for f in feats if f not in cats]

    def fit(self, df: pd.DataFrame):
        Z = self._num(df)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-6
        self.levels = {c: df[c].astype(str).value_counts().index[:20].tolist() for c in self.cats}
        return self

    def _num(self, df):
        X = df[self.num].to_numpy(np.float64)
        return np.sign(X) * np.log1p(np.abs(X))

    def transform(self, df) -> np.ndarray:
        Z = (self._num(df) - self.mu) / self.sd
        Z = np.clip(Z, -20, 20)
        oh = [(df[c].astype(str).to_numpy()[:, None] == np.array(self.levels[c])[None, :]).astype(np.float64)
              for c in self.cats]
        return np.hstack([Z] + oh).astype(np.float32)


def tree_matrix(df, feats, cats, cat_maps=None):
    X = df[feats].copy()
    maps = cat_maps or {}
    for c in cats:
        if X[c].dtype == object or str(X[c].dtype).startswith(("string", "str")):
            if c not in maps:
                maps[c] = {v: i for i, v in enumerate(sorted(X[c].astype(str).unique()))}
            X[c] = X[c].astype(str).map(maps[c]).fillna(-1)
    return X.to_numpy(np.float32), maps


# ---------------------------------------------------------------- LightGBM
class LGBClassifier:
    def __init__(self, seed, n_estimators=400, num_leaves=63, lr=0.1):
        import lightgbm as lgb
        self.m = lgb.LGBMClassifier(objective="multiclass", n_estimators=n_estimators, learning_rate=lr,
                                    num_leaves=num_leaves, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                    reg_lambda=1.0, class_weight="balanced", random_state=seed,
                                    n_jobs=NTHREADS, verbose=-1)

    def fit(self, X, y, Xv=None, yv=None):
        import lightgbm as lgb
        kw = {}
        if Xv is not None:
            kw = dict(eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(30, verbose=False)])
        self.m.fit(X, y, **kw)
        return self

    def logits(self, X):
        return self.m.predict(X, raw_score=True)


# ---------------------------------------------------------------- MLP
class _MLP(nn.Module):
    def __init__(self, d, k, h=(256, 128, 64), p=0.1):
        super().__init__()
        layers, prev = [], d
        for w in h:
            layers += [nn.Linear(prev, w), nn.BatchNorm1d(w), nn.ReLU(), nn.Dropout(p)]
            prev = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(prev, k)

    def forward(self, x):
        e = self.body(x)
        return self.head(e), e


class _AE(nn.Module):
    def __init__(self, d, h=128, z=16):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, z))
        self.dec = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def _batches(n, bs, rng):
    p = rng.permutation(n)
    for i in range(0, n, bs):
        yield p[i:i + bs]


def _train(model, loss_fn, Xtr, ytr, Xv, yv, seed, epochs=40, bs=1024, lr=1e-3, patience=5):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    Xtr_t, Xv_t = torch.from_numpy(Xtr), torch.from_numpy(Xv)
    ytr_t = None if ytr is None else torch.from_numpy(ytr)
    yv_t = None if yv is None else torch.from_numpy(yv)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        for b in _batches(len(Xtr), bs, rng):
            opt.zero_grad()
            loss = loss_fn(model, Xtr_t[b], None if ytr_t is None else ytr_t[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([loss_fn(model, Xv_t[i:i + 8192], None if yv_t is None else yv_t[i:i + 8192]).item()
                                for i in range(0, len(Xv), 8192)]))
        hist.append(vl)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return hist


class MLPClassifier:
    def __init__(self, seed, epochs=40):
        self.seed, self.epochs = seed, epochs

    def fit(self, X, y, Xv, yv):
        k = int(max(y.max(), yv.max()) + 1)
        cnt = np.bincount(y, minlength=k).astype(np.float64)
        w = torch.tensor(len(y) / (k * np.maximum(cnt, 1)), dtype=torch.float32)
        self.net = _MLP(X.shape[1], k)
        ce = nn.CrossEntropyLoss(weight=w)
        self.hist = _train(self.net, lambda m, xb, yb: ce(m(xb)[0], yb), X, y.astype(np.int64), Xv,
                           yv.astype(np.int64), self.seed, self.epochs)
        return self

    @torch.no_grad()
    def forward(self, X):
        L, E = [], []
        for i in range(0, len(X), 16384):
            l, e = self.net(torch.from_numpy(X[i:i + 16384]))
            L.append(l.numpy()); E.append(e.numpy())
        return np.vstack(L), np.vstack(E)


class AutoEncoder:
    def __init__(self, seed, epochs=40):
        self.seed, self.epochs = seed, epochs

    def fit(self, X, Xv):
        self.net = _AE(X.shape[1])
        mse = nn.MSELoss()
        self.hist = _train(self.net, lambda m, xb, yb: mse(m(xb), xb), X, None, Xv, None, self.seed, self.epochs)
        return self

    @torch.no_grad()
    def score(self, X):
        out = []
        for i in range(0, len(X), 16384):
            xb = torch.from_numpy(X[i:i + 16384])
            out.append(((self.net(xb) - xb) ** 2).mean(1).numpy())
        return np.concatenate(out)


class KNNScorer:
    """Mean Euclidean distance to the k nearest reference (training) points."""

    def __init__(self, k=10, max_ref=50_000, seed=0):
        self.k, self.max_ref, self.seed = k, max_ref, seed

    def fit(self, R, y=None):
        rng = np.random.default_rng(self.seed)
        if len(R) > self.max_ref:
            if y is not None:   # stratified reference subsample
                idx = []
                for c in np.unique(y):
                    ic = np.flatnonzero(y == c)
                    idx.append(rng.choice(ic, max(1, int(round(self.max_ref * len(ic) / len(R)))), replace=False))
                idx = np.concatenate(idx)
            else:
                idx = rng.choice(len(R), self.max_ref, replace=False)
            R = R[idx]
        self.R = torch.from_numpy(np.ascontiguousarray(R, dtype=np.float32))
        return self

    @torch.no_grad()
    def score(self, Q):
        out = []
        for i in range(0, len(Q), 2048):
            d = torch.cdist(torch.from_numpy(np.ascontiguousarray(Q[i:i + 2048], dtype=np.float32)), self.R)
            out.append(d.topk(self.k, largest=False).values.mean(1).numpy())
        return np.concatenate(out)


class IForestScorer:
    def __init__(self, seed):
        from sklearn.ensemble import IsolationForest
        self.m = IsolationForest(n_estimators=200, max_samples=256, random_state=seed, n_jobs=NTHREADS)

    def fit(self, X):
        self.m.fit(X)
        return self

    def score(self, X):
        return -self.m.score_samples(X)


def softmax(L):
    L = L - L.max(1, keepdims=True)
    e = np.exp(L)
    return e / e.sum(1, keepdims=True)


def msp_score(L):
    return 1.0 - softmax(L).max(1)


def energy_score(L, T=1.0):
    m = L.max(1)
    return -(m + T * np.log(np.exp((L - m[:, None]) / T).sum(1)))
