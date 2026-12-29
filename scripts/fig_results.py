"""Result figures (Figs. 3-8) from results/tables/*.csv and the raw result files.
Run after scripts/collect.sh and scripts/aggregate.py."""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import plt, save, PAL, GREY, DOUBLE, SINGLE, fam_colors

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = os.path.join(ROOT, "results"); T = os.path.join(R, "tables")
DSN = {"cic2017": "CIC-IDS2017", "cic2018": "CSE-CIC-IDS2018", "unsw": "UNSW-NB15"}
SC = ["lgb_msp", "lgb_energy", "mlp_msp", "mlp_energy", "knn_emb", "knn_in", "ae_rec", "iforest", "combo", "combo_max"]
SCN = {"lgb_msp": "LGB-MSP", "lgb_energy": "LGB-energy", "mlp_msp": "MLP-MSP", "mlp_energy": "MLP-energy",
       "knn_emb": "kNN-emb", "knn_in": "kNN-input", "ae_rec": "AE-rec", "iforest": "IForest", "combo": "Combo-mean",
       "combo_max": "Combo-max"}
STN = {"static": "Static", "random": "Random", "uncertainty": "Uncertainty", "conformal": "Conformal (ours)",
       "conformal_prop": "Conformal+prop (ours)", "full": "Full labels"}
STC = {"static": GREY, "random": PAL[5], "uncertainty": PAL[1], "conformal": PAL[6], "conformal_prop": PAL[7], "full": PAL[3]}
runs = pd.read_csv(os.path.join(T, "lofo_all_runs.csv"))
DS = [d for d in ["cic2017", "cic2018", "unsw"] if d in set(runs.dataset)]


def fig3():
    pf = pd.read_csv(os.path.join(T, "auroc_per_family.csv")).set_index(["dataset", "heldout"])
    widths = [len(pf.loc[d]) for d in DS]
    fig, axes = plt.subplots(1, len(DS), figsize=(DOUBLE, 3.0), gridspec_kw={"width_ratios": widths, "wspace": 0.08})
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap("RdBu_r")
    for ax, d in zip(axes, DS):
        m = pf.loc[d][SC].T
        im = ax.imshow(m.values, cmap="PuOr_r", vmin=0, vmax=1, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                ax.text(j, i, f"{v:.2f}"[1:] if v < 0.995 else "1.0", ha="center", va="center", fontsize=5.6,
                        color="white" if (v < 0.2 or v > 0.85) else "black")
        ax.set_xticks(range(m.shape[1])); ax.set_xticklabels(m.columns, rotation=50, ha="right", fontsize=6.5)
        ax.set_yticks(range(len(SC))); ax.set_yticklabels([SCN[s] for s in SC] if ax is axes[0] else [], fontsize=6.8)
        ax.set_title(DSN[d] + " (held-out family)", fontsize=7.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01); cb.set_label("AUROC (unknown vs known)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    save(fig, "fig3_auroc_heatmap")


def fig4():
    v = pd.read_csv(os.path.join(T, "validity.csv"))
    files = [f for f in glob.glob(os.path.join(R, "*", "results", "lofo", "*", "k1", "*.json"))]
    grp = []
    for f in files:
        r = json.load(open(f))
        for var in ("marginal", "mondrian"):
            for g, x in r["detect"]["combo_max"][f"{var}@0.05"]["fpr_by_pred_group"].items():
                grp.append({"dataset": r["dataset"], "variant": var, "group": g, "fpr": x})
    grp = pd.DataFrame(grp)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), gridspec_kw={"width_ratios": [1, 1.5], "wspace": 0.3})
    ax = axes[0]
    off = {"marginal": -0.0015, "mondrian": 0.0015}
    mk = {"cic2017": "o", "cic2018": "s", "unsw": "^"}
    for d in DS:
        for var, c in (("marginal", PAL[0]), ("mondrian", PAL[6])):
            g = v[(v.dataset == d) & (v.variant == var)].sort_values("alpha")
            x = g.alpha + off[var] + {"cic2017": -0.001, "cic2018": 0, "unsw": 0.001}[d]
            ax.errorbar(x, g.fpr_mean, yerr=[g.fpr_mean - g.fpr_min, g.fpr_max - g.fpr_mean], fmt=mk[d], color=c,
                        ms=3.2, lw=0.7, capsize=1.5, label=f"{DSN[d]}, {var.replace('mondrian', 'Mondrian')}")
    ax.plot([0, 0.11], [0, 0.11], color="black", lw=0.6, ls="--")
    ax.text(0.075, 0.068, "FPR = $\\alpha$", rotation=33, fontsize=6.3)
    ax.set_xlabel("nominal level $\\alpha$"); ax.set_ylabel("empirical FPR on known test flows")
    ax.set_xlim(0, 0.11); ax.set_ylim(0, 0.13)
    ax.set_title("(a) Validity (all scores, families, seeds)")
    ax.legend(fontsize=5.6, loc="upper left", handletextpad=0.2)
    ax = axes[1]
    pos, labels, data, cols = [], [], [], []
    p = 0
    for d in DS:
        for var, c in (("marginal", PAL[0]), ("mondrian", PAL[6])):
            data.append(grp[(grp.dataset == d) & (grp.variant == var)].fpr.values); pos.append(p); cols.append(c)
            p += 1
        labels.append((p - 1.5, DSN[d])); p += 0.8
    bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", ms=2, alpha=0.5), medianprops=dict(color="black", lw=0.8))
    for b, c in zip(bp["boxes"], cols):
        b.set_facecolor(c); b.set_alpha(0.55); b.set_linewidth(0.6)
    ax.axhline(0.05, color="black", ls="--", lw=0.6)
    ax.set_xticks([x for x, _ in labels]); ax.set_xticklabels([l for _, l in labels])
    ax.set_ylim(-0.01, min(1.0, grp.fpr.max() * 1.08))
    ax.set_ylabel("FPR within each predicted class")
    ax.set_title("(b) Group-wise FPR at $\\alpha$ = 0.05 (Combo-max), groups = predicted class", fontsize=7.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=PAL[0], alpha=0.55, label="marginal"), Patch(fc=PAL[6], alpha=0.55, label="Mondrian")],
              loc="upper right", fontsize=6.3)
    save(fig, "fig4_validity")


def fig5():
    tp = pd.read_csv(os.path.join(T, "tpr05_per_family.csv")).set_index(["dataset", "heldout"])
    show = ["lgb_msp", "knn_in", "ae_rec", "combo", "combo_max"]
    fig, axes = plt.subplots(1, len(DS), figsize=(DOUBLE, 2.3), sharey=True,
                             gridspec_kw={"width_ratios": [len(tp.loc[d]) for d in DS], "wspace": 0.05})
    for ax, d in zip(np.atleast_1d(axes), DS):
        m = tp.loc[d][show]
        x = np.arange(len(m)); w = 0.8 / len(show)
        for i, s in enumerate(show):
            ax.bar(x + (i - (len(show) - 1) / 2) * w, m[s], w, color=PAL[[0, 2, 4, 1, 6][i]], label=SCN[s], lw=0)
        ax.set_xticks(x); ax.set_xticklabels(m.index, rotation=45, ha="right", fontsize=6.3)
        ax.set_title(DSN[d], fontsize=7.5); ax.set_ylim(0, 1.05)
        ax.axhline(0.05, color="black", lw=0.5, ls=":")
    np.atleast_1d(axes)[0].set_ylabel("unknown TPR at $\\alpha$ = 0.05 (Mondrian)")
    np.atleast_1d(axes)[0].legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.1), fontsize=6.3)
    save(fig, "fig5_tpr_per_family")


def fig6(cases):
    fig, axes = plt.subplots(1, len(cases), figsize=(DOUBLE, 2.1), gridspec_kw={"wspace": 0.3})
    for ax, (ds, fam, score, tag) in zip(axes, cases):
        f = glob.glob(os.path.join(R, "*", "results", "npz", f"{ds}_k1_{fam}_s0.npz"))[0]
        z = np.load(f, allow_pickle=True)
        cal, te, un = z[f"cal_{score}"], z[f"te_{score}"], z[f"unk_{score}"]
        lo, hi = np.quantile(np.r_[te, un], [0.001, 0.999])
        if score.startswith("knn") or score.startswith("ae"):
            tr = lambda a: np.log10(np.maximum(a, 1e-6)); lo, hi = tr(np.array([lo, hi])); xl = f"log$_{{10}}$ {SCN[score]} score"
        else:
            tr = lambda a: a; xl = f"{SCN[score]} score"
        bins = np.linspace(lo, hi, 50)
        ben = z["classes"][z["y_te"]] == "Benign"
        ax.hist(tr(te[ben]), bins, density=True, color=GREY, alpha=0.6, label="known: benign")
        ax.hist(tr(te[~ben]), bins, density=True, color=PAL[1], alpha=0.6, label="known: attacks")
        ax.hist(tr(un), bins, density=True, histtype="step", color=PAL[6], lw=1.2, label=f"unknown: {fam}")
        thr = np.quantile(cal, 0.95)
        ax.axvline(tr(np.array([thr]))[0], color="black", ls="--", lw=0.7)
        ax.text(tr(np.array([thr]))[0], ax.get_ylim()[1] * 0.92, " marginal\n threshold\n $\\alpha$=0.05", fontsize=5.6, va="top")
        tpr = float((un >= thr).mean())
        ax.set_title(f"({tag}) {DSN[ds]}, held-out {fam}\nTPR = {tpr:.2f} at 5% FPR", fontsize=7)
        ax.set_xlabel(xl); ax.set_yticks([])
        ax.legend(fontsize=5.5, loc="upper left")
    axes[0].set_ylabel("density")
    save(fig, "fig6_score_distributions")


def stream_frames(ds):
    out = []
    for f in glob.glob(os.path.join(R, "*", "results", "stream", ds, "*_s*.csv")):
        st, s = os.path.basename(f)[:-4].rsplit("_s", 1)
        d = pd.read_csv(f); d["strategy"] = st; d["seed"] = int(s); out.append(d)
    meta = json.load(open(sorted(glob.glob(os.path.join(R, "*", "results", "stream", ds, "summary_s0.json")))[0]))
    return pd.concat(out), meta


def fig7(ds="cic2017"):
    df, meta = stream_frames(ds)
    fig, axes = plt.subplots(2, 1, figsize=(DOUBLE, 3.9), sharex=True, gridspec_kw={"hspace": 0.42, "height_ratios": [1, 1]})
    wd = np.array(meta["window_day"])
    bounds = [i for i in range(1, len(wd)) if wd[i] != wd[i - 1]]
    ax = axes[0]
    st = df[df.strategy == "static"].groupby("window")
    m = st[["unseen_flag_rate", "benign_flag_rate", "attack_recall_closed"]].mean()
    ax.plot(m.index, m.unseen_flag_rate, color=PAL[6], lw=1.0, label="unseen-family flows flagged (conformal, $\\alpha$ = 0.05)")
    ax.plot(m.index, m.attack_recall_closed, color=PAL[0], lw=1.0, ls="-.", label="attack recall of the closed-set model")
    ax.plot(m.index, m.benign_flag_rate, color=GREY, lw=0.9, label="benign flows flagged (false alarms)")
    ax.axhline(0.05, color="black", lw=0.5, ls=":")
    ax.set_ylabel("rate (static model)"); ax.set_ylim(-0.03, 1.12)
    ax.legend(loc="center left", fontsize=6.2, bbox_to_anchor=(0.0, 0.42))
    ax.set_title(f"(a) {DSN[ds]} stream without updates: conformal alarms on unseen families", fontsize=7.5, pad=26)
    for fam, w0 in sorted(meta["first_window"].items(), key=lambda t: t[1]):
        if fam in meta["init_families"]:
            continue
        ax.annotate(f"{fam}\narrives", xy=(w0, 1.0), xytext=(w0, 1.09), fontsize=5.8, ha="center", va="bottom",
                    arrowprops=dict(arrowstyle="-|>", lw=0.5, color="black"), annotation_clip=False)
    ax = axes[1]
    for s in ["static", "random", "uncertainty", "conformal", "conformal_prop", "full"]:
        g = df[df.strategy == s].groupby("window").attack_recall_open
        mu = g.mean().rolling(3, min_periods=1).mean()
        ax.plot(mu.index, mu, color=STC[s], lw=1.0 if "conformal" in s else 0.8, label=STN[s],
                ls="--" if s == "full" else "-")
    ax.set_ylabel("open-world attack recall\n(3-window mean)"); ax.set_xlabel("window (2,000 flows each)")
    ax.legend(ncol=3, fontsize=6.0, loc="lower right")
    ax.set_title("(b) Attack recall with budgeted updates (B = 20 labels per window)", fontsize=7.5)
    for a in axes:
        for b in bounds:
            a.axvline(b - 0.5, color="#bbbbbb", lw=0.5, ls="--")
    days = ["Wed", "Thu", "Fri"] if ds == "cic2017" else None
    starts = [0] + bounds
    for i, s0 in enumerate(starts):
        lab = (days[i] if days and i < len(days) else f"day {wd[s0] + 1}")
        axes[1].text(s0 + 0.3, 0.02, lab, fontsize=6, color="#555555", transform=axes[1].get_xaxis_transform())
    save(fig, f"fig7_stream_timeline_{ds}")


def fig8():
    sd = pd.read_csv(os.path.join(T, "stream_all_runs.csv"))
    dss = [d for d in ["cic2017", "cic2018"] if d in set(sd.dataset)]
    fig, axes = plt.subplots(1, len(dss) + 1, figsize=(DOUBLE, 2.4), gridspec_kw={"wspace": 0.35})
    for ax, ds in zip(axes, dss):
        df, meta = stream_frames(ds)
        for s in ["static", "random", "uncertainty", "conformal", "conformal_prop", "full"]:
            g = df[df.strategy == s].sort_values("window")
            g = g.assign(cum=g.groupby("seed").macro_f1.transform(lambda x: x.expanding().mean()))
            mu = g.groupby("window").cum.mean(); sdv = g.groupby("window").cum.std()
            ax.plot(mu.index, mu, color=STC[s], label=STN[s], ls="--" if s == "full" else "-", lw=1.0)
            ax.fill_between(mu.index, mu - sdv, mu + sdv, color=STC[s], alpha=0.15, lw=0)
        ax.set_title(f"({'ab'[dss.index(ds)]}) {DSN[ds]}", fontsize=7.5)
        ax.set_xlabel("window"); ax.set_ylabel("cumulative mean macro-F1")
    axes[0].legend(fontsize=5.6, loc="lower left")
    ax = axes[-1]
    for i, ds in enumerate(dss):
        g = sd[sd.dataset == ds]
        for s in ["random", "uncertainty", "conformal", "conformal_prop", "full"]:
            x = g[g.strategy == s]
            ax.scatter(x.labels_used, x.mean_macro_f1, s=9, color=STC[s], marker="os"[i], alpha=0.8, lw=0,
                       label=STN[s] if i == 0 else None)
    ax.set_xscale("log"); ax.set_xlabel("labels used (log)"); ax.set_ylabel("mean prequential macro-F1")
    ax.set_title(f"({'abc'[len(dss)]}) Labels vs. F1 (o: {DSN[dss[0]]}" + (f", s: {DSN[dss[1]]})" if len(dss) > 1 else ")"), fontsize=7)
    save(fig, "fig8_adaptation")


if __name__ == "__main__":
    which = sys.argv[1:] or ["3", "4", "5", "6", "7", "8"]
    if "3" in which: fig3()
    if "4" in which: fig4()
    if "5" in which: fig5()
    if "6" in which:
        cases = [c for c in [("cic2017", "WebAttack", "combo_max", "a"), ("cic2018", "Infiltration", "combo_max", "b"),
                             ("unsw", "Analysis", "knn_in", "c")]
                 if glob.glob(os.path.join(R, "*", "results", "npz", f"{c[0]}_k1_{c[1]}_s0.npz"))]
        fig6(cases)
    if "7" in which:
        for ds in ["cic2017", "cic2018"]:
            if glob.glob(os.path.join(R, "*", "results", "stream", ds, "summary_s0.json")):
                fig7(ds)
    if "8" in which and os.path.exists(os.path.join(T, "stream_all_runs.csv")) and len(pd.read_csv(os.path.join(T, "stream_all_runs.csv"))):
        fig8()
    print("figures done")
