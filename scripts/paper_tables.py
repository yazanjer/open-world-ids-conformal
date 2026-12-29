"""Tables for the manuscript (paper/tables/*.csv), from results/tables/lofo_all_runs.csv,
results/tables/stream_all_runs.csv, the data summaries and the statistics in results/tables/.
Mean +- SD: SD over seeds of the per-seed mean over held-out families (seed variability)."""
import glob, json, os
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = os.path.join(ROOT, "results"); T = os.path.join(R, "tables"); P = os.path.join(ROOT, "paper", "tables")
os.makedirs(P, exist_ok=True)
DSN = {"cic2017": "CIC-IDS2017", "cic2018": "CSE-CIC-IDS2018", "unsw": "UNSW-NB15"}
SC = ["lgb_msp", "lgb_energy", "mlp_msp", "mlp_energy", "knn_emb", "knn_in", "ae_rec", "iforest", "combo", "combo_max"]
SCN = {"lgb_msp": "LGB-MSP", "lgb_energy": "LGB-energy", "mlp_msp": "MLP-MSP", "mlp_energy": "MLP-energy",
       "knn_emb": "kNN-embedding", "knn_in": "kNN-input", "ae_rec": "AE reconstruction", "iforest": "Isolation forest",
       "combo": "Combo-mean", "combo_max": "Combo-max"}
STN = {"static": "Static", "random": "Random", "uncertainty": "Uncertainty", "conformal": "Conformal (ours)",
       "conformal_prop": "Conformal + propagation (ours)", "full": "Full labels (reference)"}
runs = pd.read_csv(os.path.join(T, "lofo_all_runs.csv"))
DS = [d for d in ["cic2017", "cic2018", "unsw"] if d in set(runs.dataset)]


def seed_ms(df, col, dec=3):
    per_seed = df.groupby("seed")[col].mean()
    return f"{per_seed.mean():.{dec}f} ± {per_seed.std(ddof=1):.{dec}f}"


def table1():
    fams, cols = {}, {}
    for d in DS:
        f = sorted(glob.glob(os.path.join(R, "*", "results", "data", f"{d}_summary.json")))[0]
        s = json.load(open(f)); cols[d] = s
        for k, v in s["families"].items():
            fams.setdefault(k, {})[d] = v
    order = ["Benign"] + sorted(k for k in fams if k != "Benign")
    rows = [["Family"] + [DSN[d] for d in DS]]
    for k in order:
        rows.append([k] + [f"{fams[k][d]:,}" if d in fams[k] else "-" for d in DS])
    rows.append(["Total"] + [f"{cols[d]['rows']:,}" for d in DS])
    rows.append(["Attack families"] + [str(len(cols[d]["families"]) - 1) for d in DS])
    pd.DataFrame(rows[1:], columns=rows[0]).to_csv(os.path.join(P, "table1_datasets.csv"), index=False)


def table2():
    k1 = runs[runs.k == 1]
    head = ["Score"] + [f"{DSN[d]} {m}" for d in DS for m in ("AUROC", "TPR@0.05")]
    rows = []
    for s in SC:
        r = [SCN[s]]
        for d in DS:
            g = k1[(k1.dataset == d) & (k1.score == s)]
            r += [seed_ms(g, "auroc"), seed_ms(g, "tpr_mondrian_0.05")]
        rows.append(r)
    r = ["Closed-set macro-F1 (LightGBM)"]
    for d in DS:
        g = k1[(k1.dataset == d) & (k1.score == "combo")]
        r += [seed_ms(g, "f1_lgb"), ""]
    rows.append(r)
    r = ["Closed-set macro-F1 (MLP)"]
    for d in DS:
        g = k1[(k1.dataset == d) & (k1.score == "combo")]
        r += [seed_ms(g, "f1_mlp"), ""]
    rows.append(r)
    pd.DataFrame(rows, columns=head).to_csv(os.path.join(P, "table2_detection.csv"), index=False)


def table3():
    s = json.load(open(os.path.join(T, "summary.json")))
    sa, st = s["stats_auroc"], s["stats_tpr05"]
    pa = {t["other"]: t["p_holm"] for t in sa["tests"]}
    pt = {t["other"]: t["p_holm"] for t in st["tests"]}
    rows = []
    for sc in sorted(SC, key=lambda x: sa["mean_rank"][x]):
        rows.append([SCN[sc], f"{sa['mean_rank'][sc]:.2f}", f"{sa['mean_auroc_by_score'][sc]:.3f}",
                     "reference" if sc == sa["best"] else f"{pa[sc]:.3g}",
                     f"{st['mean_by_score'][sc]:.3f}", "reference" if sc == st["best"] else f"{pt[sc]:.3g}"])
    pd.DataFrame(rows, columns=["Score", "Mean rank (AUROC)", "Mean AUROC", "Holm p vs best (AUROC)",
                                "Mean TPR@0.05", "Holm p vs best (TPR)"]).to_csv(os.path.join(P, "table3_stats.csv"), index=False)
    return sa, st


def table4():
    dd = [d for d in DS if ((runs.dataset == d) & (runs.k == 2)).any()]
    head = ["Score"] + [f"{DSN[d]} {k}" for d in dd for k in ("k=1", "k=2")]
    rows = []
    for s in SC:
        r = [SCN[s]]
        for d in dd:
            for k in (1, 2):
                g = runs[(runs.dataset == d) & (runs.k == k) & (runs.score == s)]
                if k == 2:
                    g = g[g.seed <= 2]
                r.append(f"{g.groupby('seed').auroc.mean().mean():.3f} / {g.groupby('seed')['tpr_mondrian_0.05'].mean().mean():.3f}")
        rows.append(r)
    r = ["Closed-set macro-F1 (LightGBM)"]
    for d in dd:
        for k in (1, 2):
            g = runs[(runs.dataset == d) & (runs.k == k) & (runs.score == "combo")]
            if k == 2:
                g = g[g.seed <= 2]
            r.append(f"{g.groupby('seed').f1_lgb.mean().mean():.3f}")
    rows.append(r)
    pd.DataFrame(rows, columns=head).to_csv(os.path.join(P, "table4_k1_k2.csv"), index=False)


def table5():
    f = os.path.join(T, "stream_all_runs.csv")
    if not os.path.exists(f):
        return
    sd = pd.read_csv(f)
    if not len(sd):
        return
    rows = []
    for d in [x for x in ["cic2017", "cic2018"] if x in set(sd.dataset)]:
        for s in ["static", "random", "uncertainty", "conformal", "conformal_prop", "full"]:
            g = sd[(sd.dataset == d) & (sd.strategy == s)]
            if not len(g):
                continue
            m = lambda c, dec=3: f"{g[c].mean():.{dec}f} ± {g[c].std(ddof=1):.{dec}f}"
            rows.append([DSN[d], STN[s], f"{g.labels_used.mean():.0f}", m("mean_macro_f1"), m("mean_attack_recall_open"),
                         m("mean_benign_far_open"), m("delay_mean", 1), f"{g.never_learned.mean():.1f}", str(len(g))])
    pd.DataFrame(rows, columns=["Dataset", "Strategy", "Labels", "Macro-F1", "Attack recall (open)", "Benign false alarms",
                                "Delay (windows)", "Families never learned", "Seeds"]).to_csv(os.path.join(P, "table5_stream.csv"), index=False)


if __name__ == "__main__":
    table1(); table2(); table3(); table4(); table5()
    for f in sorted(glob.glob(os.path.join(P, "*.csv"))):
        print("==", os.path.basename(f)); print(open(f).read())
