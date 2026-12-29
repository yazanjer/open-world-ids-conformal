"""Aggregate run outputs (results/<branch>/results/...) into tables used by the manuscript.
Writes results/tables/*.csv and results/tables/summary.json."""
import glob, json, os, itertools
import numpy as np
import pandas as pd
from scipy import stats

R = "results"
OUT = os.path.join(R, "tables"); os.makedirs(OUT, exist_ok=True)
SCORES = ["lgb_msp", "lgb_energy", "mlp_msp", "mlp_energy", "knn_emb", "knn_in", "ae_rec", "iforest", "combo", "combo_max"]
DS = ["cic2017", "cic2018", "unsw"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj


def ms(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return f"{x.mean():.3f} ± {x.std(ddof=1) if len(x) > 1 else 0:.3f}"


def load_lofo():
    rows = []
    for f in glob.glob(f"{R}/*/results/lofo/*/k*/*.json"):
        r = json.load(open(f))
        base = {"dataset": r["dataset"], "k": len(r["heldout"]), "heldout": "+".join(r["heldout"]), "seed": r["seed"],
                "f1_lgb": r["closed"]["lgb"]["macro_f1"], "f1_mlp": r["closed"]["mlp"]["macro_f1"],
                "n_unk": r["n"]["unk"], "n_te": r["n"]["te"], "n_cal": r["n"]["cal"], "file": f, "commit": r.get("commit")}
        for s in SCORES:
            d = r["detect"][s]
            row = dict(base, score=s, auroc=d["auroc"], aupr=d["aupr"])
            for var in ("marginal", "mondrian"):
                for a in ("0.01", "0.05", "0.1"):
                    e = d[f"{var}@{a}"]
                    row[f"tpr_{var}_{a}"] = e["tpr_unknown"]; row[f"fpr_{var}_{a}"] = e["fpr_known"]
                    row[f"fprben_{var}_{a}"] = e["fpr_benign"]
                    if var == "mondrian" and a == "0.05":
                        g = e["fpr_by_pred_group"]
                        row["mond_group_fpr_max"] = max(g.values()); row["mond_group_fpr_min"] = min(g.values())
                        row["unk_alarm"] = e["unk_alarm"]; row["unk_closed_alarm"] = e["unk_closed_alarm"]
                        row["benign_alarm"] = e["benign_alarm"]; row["benign_closed_alarm"] = e["benign_closed_alarm"]
            rows.append(row)
    return pd.DataFrame(rows)


def lofo_tables(df, summ):
    k1 = df[df.k == 1]
    # closed-set accuracy
    c = k1[k1.score == "combo"].groupby("dataset").agg(f1_lgb=("f1_lgb", ms), f1_mlp=("f1_mlp", ms), runs=("seed", "size"))
    c.to_csv(f"{OUT}/closed_set.csv"); summ["closed_set"] = c.to_dict("index")
    # detection per score
    t = k1.groupby(["dataset", "score"]).agg(auroc=("auroc", ms), aupr=("aupr", ms),
                                             tpr_mond_05=("tpr_mondrian_0.05", ms), fpr_mond_05=("fpr_mondrian_0.05", ms),
                                             tpr_marg_05=("tpr_marginal_0.05", ms), fpr_marg_05=("fpr_marginal_0.05", ms),
                                             tpr_mond_01=("tpr_mondrian_0.01", ms), n=("seed", "size"))
    t.to_csv(f"{OUT}/detection_k1.csv"); summ["detection_k1"] = {f"{a}|{b}": v for (a, b), v in t.to_dict("index").items()}
    # numeric means for ranking
    num = k1.groupby(["dataset", "score"])[["auroc", "tpr_mondrian_0.05", "tpr_marginal_0.05"]].mean().unstack(0)
    num.to_csv(f"{OUT}/detection_k1_means.csv")
    # per-family AUROC (seed mean) for each dataset
    pf = k1.groupby(["dataset", "heldout", "score"])["auroc"].mean().unstack("score")[SCORES]
    pf.to_csv(f"{OUT}/auroc_per_family.csv")
    pf_sd = k1.groupby(["dataset", "heldout", "score"])["auroc"].std().unstack("score")[SCORES]
    pf_sd.to_csv(f"{OUT}/auroc_per_family_sd.csv")
    tp = k1.groupby(["dataset", "heldout", "score"])["tpr_mondrian_0.05"].mean().unstack("score")[SCORES]
    tp.to_csv(f"{OUT}/tpr05_per_family.csv")
    # validity: empirical FPR vs alpha, pooled over all scores, families, seeds
    v = []
    for (d, var, a), g in [((d, var, a), k1[k1.dataset == d]) for d in k1.dataset.unique()
                           for var in ("marginal", "mondrian") for a in ("0.01", "0.05", "0.1")]:
        x = g[f"fpr_{var}_{a}"]; b = g[f"fprben_{var}_{a}"]
        v.append({"dataset": d, "variant": var, "alpha": float(a), "fpr_mean": x.mean(), "fpr_sd": x.std(),
                  "fpr_min": x.min(), "fpr_max": x.max(), "fpr_benign_mean": b.mean(), "n_runs": len(x),
                  "frac_runs_above_alpha_plus_2se": float((x > float(a) + 2 * np.sqrt(float(a) * (1 - float(a)) / g["n_cal"])).mean())})
    v = pd.DataFrame(v); v.to_csv(f"{OUT}/validity.csv", index=False); summ["validity"] = v.to_dict("records")
    g = k1[k1.score.isin(["combo", "combo_max"])].groupby(["dataset", "score"])[["mond_group_fpr_max", "mond_group_fpr_min"]].agg(["mean", "max", "min"])
    g.to_csv(f"{OUT}/mondrian_group_fpr.csv")
    # alarms: closed-set vs open-world for unknowns and benign, per family (combo, Mondrian, alpha .05)
    al = k1[k1.score.isin(["combo", "combo_max"])].groupby(["dataset", "score", "heldout"]).agg(
        unk_closed_alarm=("unk_closed_alarm", "mean"), unk_open_alarm=("unk_alarm", "mean"),
        benign_closed_alarm=("benign_closed_alarm", "mean"), benign_open_alarm=("benign_alarm", "mean"),
        n_unknown=("n_unk", "mean"))
    al.to_csv(f"{OUT}/alarms_k1.csv"); summ["alarms_k1"] = {"|".join(k): v for k, v in al.to_dict("index").items()}
    # statistics: units = (dataset, family), seed-averaged AUROC; Friedman + Wilcoxon vs best, Holm
    piv = k1.groupby(["dataset", "heldout", "score"])["auroc"].mean().unstack("score")[SCORES].dropna()
    fr = stats.friedmanchisquare(*[piv[s] for s in SCORES])
    best = piv.mean().idxmax()
    tests = []
    for s in SCORES:
        if s == best:
            continue
        w = stats.wilcoxon(piv[best], piv[s])
        tests.append({"ref": best, "other": s, "mean_diff": float((piv[best] - piv[s]).mean()), "W": float(w.statistic), "p": float(w.pvalue)})
    for t_, pa in zip(tests, holm([t["p"] for t in tests])):
        t_["p_holm"] = float(pa)
    pd.DataFrame(tests).to_csv(f"{OUT}/stats_auroc.csv", index=False)
    summ["stats_auroc"] = {"units": int(len(piv)), "friedman_chi2": float(fr.statistic), "friedman_p": float(fr.pvalue),
                           "best": best, "mean_auroc_by_score": piv.mean().to_dict(), "tests": tests,
                           "mean_rank": piv.rank(axis=1, ascending=False).mean().to_dict()}
    # same on TPR at alpha .05 (Mondrian)
    pivt = k1.groupby(["dataset", "heldout", "score"])["tpr_mondrian_0.05"].mean().unstack("score")[SCORES].dropna()
    bt = pivt.mean().idxmax(); tt = []
    for s in SCORES:
        if s != bt:
            w = stats.wilcoxon(pivt[bt], pivt[s], zero_method="zsplit")
            tt.append({"ref": bt, "other": s, "mean_diff": float((pivt[bt] - pivt[s]).mean()), "p": float(w.pvalue)})
    for t_, pa in zip(tt, holm([t["p"] for t in tt])):
        t_["p_holm"] = float(pa)
    pd.DataFrame(tt).to_csv(f"{OUT}/stats_tpr05.csv", index=False)
    summ["stats_tpr05"] = {"best": bt, "mean_by_score": pivt.mean().to_dict(), "tests": tt}
    # Mondrian vs marginal TPR (paired over runs, per score)
    mm = []
    for s in SCORES:
        g = k1[k1.score == s]
        w = stats.wilcoxon(g["tpr_mondrian_0.05"], g["tpr_marginal_0.05"], zero_method="zsplit")
        mm.append({"score": s, "tpr_mond": g["tpr_mondrian_0.05"].mean(), "tpr_marg": g["tpr_marginal_0.05"].mean(),
                   "fpr_mond": g["fpr_mondrian_0.05"].mean(), "fpr_marg": g["fpr_marginal_0.05"].mean(), "p": float(w.pvalue), "n": len(g)})
    for t_, pa in zip(mm, holm([t["p"] for t in mm])):
        t_["p_holm"] = float(pa)
    pd.DataFrame(mm).to_csv(f"{OUT}/mondrian_vs_marginal.csv", index=False); summ["mondrian_vs_marginal"] = mm
    # leave-two-out
    k2 = df[df.k == 2]
    if len(k2):
        t2 = k2.groupby(["dataset", "score"]).agg(auroc=("auroc", ms), tpr_mond_05=("tpr_mondrian_0.05", ms),
                                                  fpr_mond_05=("fpr_mondrian_0.05", ms), f1_lgb=("f1_lgb", ms), n=("seed", "size"))
        t2.to_csv(f"{OUT}/detection_k2.csv"); summ["detection_k2"] = {f"{a}|{b}": v for (a, b), v in t2.to_dict("index").items()}
        # k1 vs k2 comparison of mean AUROC
        cmp_ = pd.concat({"k1": k1.groupby(["dataset", "score"])["auroc"].mean(), "k2": k2.groupby(["dataset", "score"])["auroc"].mean()}, axis=1)
        cmp_.to_csv(f"{OUT}/k1_vs_k2_auroc.csv")


def load_stream():
    rows, per = [], []
    for f in glob.glob(f"{R}/*/results/stream/*/summary_s*.json"):
        m = json.load(open(f))
        for strat, s in m["summary"].items():
            d = {k: v for k, v in s.items() if k != "detection_delay_windows"}
            dl = s["detection_delay_windows"]
            d.update(dataset=m["dataset"], seed=m["seed"], strategy=strat, n_windows=m["n_windows"],
                     delay_mean=np.mean([v if v is not None else m["n_windows"] for v in dl.values()]) if dl else np.nan,
                     never_learned=int(sum(v is None for v in dl.values())))
            rows.append(d)
    return pd.DataFrame(rows)


def stream_tables(sd, summ):
    if not len(sd):
        return
    cols = ["mean_macro_f1", "mean_attack_recall_open", "mean_attack_recall_closed", "mean_benign_far_open",
            "mean_benign_flag_rate", "mean_unseen_flag_rate", "labels_used", "pseudo_labels", "pseudo_wrong", "delay_mean", "never_learned"]
    t = sd.groupby(["dataset", "strategy"])[cols].agg(ms)
    t.to_csv(f"{OUT}/stream.csv"); summ["stream"] = {f"{a}|{b}": v for (a, b), v in t.to_dict("index").items()}
    tn = sd.groupby(["dataset", "strategy"])[cols].mean(); tn.to_csv(f"{OUT}/stream_means.csv")
    tests = []
    for d in sd.dataset.unique():
        for metric in ("mean_macro_f1", "mean_attack_recall_open", "delay_mean"):
            g = sd[sd.dataset == d].pivot(index="seed", columns="strategy", values=metric)
            for ref in ("conformal", "conformal_prop"):
                for o in ("random", "uncertainty", "static"):
                    if ref in g and o in g:
                        tt = stats.ttest_rel(g[ref], g[o])
                        tests.append({"dataset": d, "ref": ref, "other": o, "metric": metric,
                                      "diff": float((g[ref] - g[o]).mean()), "t": float(tt.statistic),
                                      "p": float(tt.pvalue), "n_seeds": len(g)})
    if tests:
        for t_, pa in zip(tests, holm([t["p"] for t in tests])):
            t_["p_holm"] = float(pa)
        pd.DataFrame(tests).to_csv(f"{OUT}/stats_stream.csv", index=False); summ["stats_stream"] = tests


if __name__ == "__main__":
    summ = {}
    df = load_lofo(); df.to_csv(f"{OUT}/lofo_all_runs.csv", index=False)
    print("lofo rows", len(df), df.groupby(["dataset", "k"]).seed.size().to_dict() if len(df) else {})
    if len(df):
        lofo_tables(df, summ)
    sd = load_stream(); sd.to_csv(f"{OUT}/stream_all_runs.csv", index=False)
    print("stream rows", len(sd))
    stream_tables(sd, summ)
    json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
