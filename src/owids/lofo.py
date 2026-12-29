"""Open-world evaluation: leave-one(-k)-family-out with conformal novelty detection (Algorithms 1-3)."""
from __future__ import annotations

import json
import os
import time

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

from . import data as D
from .conformal import ECDFCombiner, marginal_pvalues, mondrian_pvalues
from .models import (AutoEncoder, IForestScorer, KNNScorer, LGBClassifier, MLPClassifier, Preprocessor,
                     energy_score, msp_score, softmax, tree_matrix)

ALPHAS = (0.01, 0.05, 0.10)
SCORES = ["lgb_msp", "lgb_energy", "mlp_msp", "mlp_energy", "knn_emb", "knn_in", "ae_rec", "iforest", "combo", "combo_max"]
# fixed a priori: one classifier-based, one distance-based and one reconstruction-based component
COMBO = ["lgb_energy", "knn_in", "ae_rec"]
_CACHE = {}


def _load(ds):
    if ds not in _CACHE:
        _CACHE[ds] = D.load(ds)
    return _CACHE[ds]


def run(ds: str, heldout: tuple, seed: int, out: str, save_npz: bool = False, fast: bool = False) -> dict:
    t0 = time.time()
    timing = {}
    df = _load(ds)
    feats, cats = D.schema(ds)
    caps = dict(benign_cap=int(os.environ.get("BENIGN_CAP", 150_000)), family_cap=int(os.environ.get("FAMILY_CAP", 25_000)),
                unknown_cap=int(os.environ.get("UNKNOWN_CAP", 20_000)))
    if fast:
        caps = dict(benign_cap=6000, family_cap=1500, unknown_cap=1000)
    tr, cal, te, unk = D.open_world_split(df, heldout, seed, **caps)
    classes = sorted(df.loc[tr, "family"].unique())
    cidx = {c: i for i, c in enumerate(classes)}
    ytr_all = df.loc[tr, "family"].map(cidx).to_numpy()
    tr_fit, va = train_test_split(tr, test_size=0.1, random_state=seed, stratify=ytr_all)
    y = {k: df.loc[v, "family"].map(cidx).to_numpy() for k, v in dict(fit=tr_fit, va=va, cal=cal, te=te).items()}
    parts = dict(fit=tr_fit, va=va, cal=cal, te=te, unk=unk)

    pp = Preprocessor(feats, cats).fit(df.loc[tr_fit])
    Xp = {k: pp.transform(df.loc[v]) for k, v in parts.items()}
    Xt, maps = {}, None
    for k, v in parts.items():
        Xt[k], maps = tree_matrix(df.loc[v], feats, cats, maps)
    timing["prep"] = time.time() - t0

    t = time.time()
    lgb = LGBClassifier(seed).fit(Xt["fit"], y["fit"], Xt["va"], y["va"])
    timing["lgb"] = time.time() - t
    t = time.time()
    mlp = MLPClassifier(seed, epochs=8 if fast else 40).fit(Xp["fit"], y["fit"], Xp["va"], y["va"])
    timing["mlp"] = time.time() - t
    t = time.time()
    ae = AutoEncoder(seed, epochs=8 if fast else 40).fit(Xp["fit"], Xp["va"])
    timing["ae"] = time.time() - t
    t = time.time()
    ifo = IForestScorer(seed).fit(Xp["fit"])
    timing["iforest"] = time.time() - t

    L_lgb = {k: lgb.logits(Xt[k]) for k in parts}
    L_mlp, E_mlp = {}, {}
    for k in parts:
        L_mlp[k], E_mlp[k] = mlp.forward(Xp[k])
    t = time.time()
    knn_e = KNNScorer(seed=seed).fit(E_mlp["fit"], y["fit"])
    knn_i = KNNScorer(seed=seed).fit(Xp["fit"], y["fit"])
    S = {}
    for k in ["va", "cal", "te", "unk"]:
        S[k] = {"lgb_msp": msp_score(L_lgb[k]), "lgb_energy": energy_score(L_lgb[k]),
                "mlp_msp": msp_score(L_mlp[k]), "mlp_energy": energy_score(L_mlp[k]),
                "knn_emb": knn_e.score(E_mlp[k]), "knn_in": knn_i.score(Xp[k]),
                "ae_rec": ae.score(Xp[k]), "iforest": ifo.score(Xp[k])}
    Mva = np.column_stack([S["va"][s] for s in COMBO])
    comb, combx = ECDFCombiner("mean").fit(Mva), ECDFCombiner("max").fit(Mva)
    for k in S:
        M = np.column_stack([S[k][s] for s in COMBO])
        S[k]["combo"], S[k]["combo_max"] = comb.transform(M), combx.transform(M)
    timing["scores"] = time.time() - t

    pred = {k: {"lgb": L_lgb[k].argmax(1), "mlp": L_mlp[k].argmax(1)} for k in parts}
    benign = cidx.get("Benign", -1)
    res = {"dataset": ds, "heldout": list(heldout), "seed": seed, "classes": classes, "caps": caps,
           "commit": os.environ.get("GIT_COMMIT"),
           "n": {k: int(len(v)) for k, v in parts.items()},
           "unknown_counts": df.loc[unk, "family"].value_counts().to_dict(),
           "lgb_best_iter": int(getattr(lgb.m, "best_iteration_", 0) or 0), "mlp_epochs": len(mlp.hist),
           "ae_epochs": len(ae.hist)}
    res["closed"] = {m: {"macro_f1": float(f1_score(y["te"], pred["te"][m], average="macro")),
                         "acc": float((y["te"] == pred["te"][m]).mean()),
                         "per_class_f1": dict(zip(classes, f1_score(y["te"], pred["te"][m], average=None,
                                                                    labels=range(len(classes))).tolist()))}
                     for m in ("lgb", "mlp")}
    # composition of the unknown flows under the closed-set classifiers
    res["unknown_pred"] = {m: {classes[c]: float((pred["unk"][m] == c).mean()) for c in range(len(classes))}
                           for m in ("lgb", "mlp")}
    lab = np.r_[np.zeros(len(te)), np.ones(len(unk))]
    det = {}
    for s in SCORES:
        model = "mlp" if s.startswith("mlp") else "lgb"
        g_cal, g_te, g_unk = pred["cal"][model], pred["te"][model], pred["unk"][model]
        sc = np.r_[S["te"][s], S["unk"][s]]
        r = {"auroc": float(roc_auc_score(lab, sc)), "aupr": float(average_precision_score(lab, sc))}
        pv = {"marginal": (marginal_pvalues(S["cal"][s], S["te"][s]), marginal_pvalues(S["cal"][s], S["unk"][s])),
              "mondrian": (mondrian_pvalues(S["cal"][s], g_cal, S["te"][s], g_te)[0],
                           mondrian_pvalues(S["cal"][s], g_cal, S["unk"][s], g_unk)[0])}
        for var, (p_te, p_unk) in pv.items():
            for a in ALPHAS:
                f_te, f_unk = p_te <= a, p_unk <= a
                key = f"{var}@{a:g}"
                ben = y["te"] == benign
                r[key] = {"fpr_known": float(f_te.mean()), "tpr_unknown": float(f_unk.mean()),
                          "fpr_benign": float(f_te[ben].mean()) if ben.any() else None,
                          "fpr_by_true_class": {classes[c]: float(f_te[y["te"] == c].mean()) for c in range(len(classes))},
                          "fpr_by_pred_group": {classes[c]: float(f_te[g_te == c].mean()) for c in np.unique(g_te)},
                          # open-world alarm = predicted attack OR flagged novel
                          "unk_alarm": float(((g_unk != benign) | f_unk).mean()),
                          "unk_closed_alarm": float((g_unk != benign).mean()),
                          "benign_alarm": float(((g_te != benign) | f_te)[ben].mean()) if ben.any() else None,
                          "benign_closed_alarm": float((g_te != benign)[ben].mean()) if ben.any() else None}
        det[s] = r
    res["detect"] = det
    timing["total"] = time.time() - t0
    res["timing_s"] = timing
    name = "+".join(heldout)
    d = os.path.join(out, "lofo", ds, f"k{len(heldout)}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{name}_s{seed}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    if save_npz:
        os.makedirs(os.path.join(out, "npz"), exist_ok=True)
        np.savez_compressed(os.path.join(out, "npz", f"{ds}_k{len(heldout)}_{name}_s{seed}.npz"),
                            y_te=y["te"], y_unk=np.full(len(unk), -1), classes=np.array(classes),
                            pred_te=pred["te"]["lgb"], pred_unk=pred["unk"]["lgb"],
                            pred_cal=pred["cal"]["lgb"], y_cal=y["cal"],
                            **{f"te_{s}": S["te"][s].astype(np.float32) for s in SCORES},
                            **{f"unk_{s}": S["unk"][s].astype(np.float32) for s in SCORES},
                            **{f"cal_{s}": S["cal"][s].astype(np.float32) for s in SCORES})
    print(f"[lofo] {ds} {name} s{seed}: F1 lgb {res['closed']['lgb']['macro_f1']:.3f} mlp "
          f"{res['closed']['mlp']['macro_f1']:.3f} | AUROC " +
          " ".join(f"{s}={det[s]['auroc']:.3f}" for s in SCORES) +
          f" | TPR@.05 mond combo_max {det['combo_max']['mondrian@0.05']['tpr_unknown']:.3f} "
          f"FPR {det['combo_max']['mondrian@0.05']['fpr_known']:.3f} | {timing['total']:.0f}s "
          f"{ {k: round(v) for k, v in timing.items()} }", flush=True)
    return res
