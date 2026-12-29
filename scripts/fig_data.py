"""Fig. 2: real data samples from each dataset (scatter of two flow features per family) and the
CIC-IDS2017 timeline of family arrivals. Inputs: results/<branch>/results/data/*_samples.csv.gz, *_timeline.csv."""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import plt, save, fam_colors, DOUBLE

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
def find(p):
    f = sorted(glob.glob(os.path.join(R, "*", "results", "data", p)))
    if not f: raise SystemExit(f"missing {p}")
    return f[0]

spec = [("cic2017", "CIC-IDS2017 (improved)", "Flow Duration", "Total Fwd Packet", 1e-6),
        ("cic2018", "CSE-CIC-IDS2018 (improved)", "Flow Duration", "Total Fwd Packet", 1e-6),
        ("unsw", "UNSW-NB15", "dur", "spkts", 1.0)]
fig = plt.figure(figsize=(DOUBLE, 4.9))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.55, wspace=0.32)
for j, (ds, title, fx, fy, scale) in enumerate(spec):
    ax = fig.add_subplot(gs[0, j])
    df = pd.read_csv(find(f"{ds}_samples.csv.gz"))
    col = fam_colors(df.family.unique())
    rng = np.random.default_rng(0)
    for f in ["Benign"] + sorted(set(df.family) - {"Benign"}):
        g = df[df.family == f]
        x = np.log10(1 + g[fx].clip(lower=0) * scale * 1e3)   # milliseconds
        yv = np.log10(1 + g[fy].clip(lower=0))
        jit = rng.normal(0, 0.02, len(g))
        ax.scatter(x, yv + jit, s=2.5, alpha=0.55 if f != "Benign" else 0.35, color=col[f], lw=0,
                   label=f, rasterized=True, zorder=1 if f == "Benign" else 2)
    ax.set_title(f"({'abc'[j]}) {title}")
    ax.set_xlabel("log$_{10}$(1 + duration [ms])")
    if j == 0:
        ax.set_ylabel("log$_{10}$(1 + forward packets)")
    lg = ax.legend(loc="upper left", markerscale=3, handletextpad=0.2, borderaxespad=0.1, ncol=1 if ds != "unsw" else 2,
                   columnspacing=0.5, fontsize=5.8)
ax = fig.add_subplot(gs[1, :])
tl = pd.read_csv(find("cic2017_timeline.csv"), parse_dates=["hour"])
col = fam_colors(tl.family.unique())
days = ["Mon 3 Jul", "Tue 4 Jul", "Wed 5 Jul", "Thu 6 Jul", "Fri 7 Jul"]
# compress the time axis: concatenate the working hours of the five days
tl["date"] = tl.hour.dt.normalize()
dates = sorted(tl.date.unique())
off = {}
pos = 0.0
for d in dates:
    h = tl[tl.date == d].hour
    off[d] = pos - (h.min() - d).total_seconds() / 3600
    pos += (h.max() - h.min()).total_seconds() / 3600 + 1.0
tl["x"] = [off[d] + (h - d).total_seconds() / 3600 for d, h in zip(tl.date, tl.hour)]
for f in ["Benign"] + sorted(set(tl.family) - {"Benign"}):
    g = tl[tl.family == f].sort_values("x")
    xs, ys = [], []
    for a, b in zip(g.x, g.n):
        if xs and a - xs[-1] > 0.3:          # break the line across gaps without flows
            xs.append(np.nan); ys.append(np.nan)
        xs.append(a); ys.append(b)
    g = pd.DataFrame({"x": xs, "n": ys})
    ax.plot(g.x, g.n, ".-" if f != "Benign" else "-", ms=2, lw=0.7, color=col[f], label=f)
for i, d in enumerate(dates):
    x0 = tl[tl.date == d].x.min()
    ax.axvline(x0 - 0.5, color="#bbbbbb", lw=0.5, ls="--")
ax.set_yscale("log")
ymax = tl.n.max() * 3
ax.set_ylim(0.8, ymax)
for i, d in enumerate(dates):
    x0 = tl[tl.date == d].x.min()
    ax.text(x0 + 0.1, ymax / 1.6, pd.Timestamp(d).strftime("%a %d %b"), fontsize=6.5, va="top")
ax.axvspan(tl.x.min() - 0.5, tl[tl.date == dates[2]].x.min() - 0.5, color="#e9eef3", zorder=0)
ax.text(tl.x.min(), 2.0, "initial labelled period (stream)", fontsize=6.3, style="italic")
ax.set_xlabel("working hours (days concatenated)")
ax.set_ylabel("flows per 15 min")
ax.set_title("(d) CIC-IDS2017 family arrivals over time")
ax.legend(ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.28), markerscale=2)
save(fig, "fig2_data_samples")
print("ok")
