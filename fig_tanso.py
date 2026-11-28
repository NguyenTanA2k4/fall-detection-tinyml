import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.stats import chi2
t = pd.read_csv(sys.argv[1]); out = sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .3, "font.size": 10})
dec = FuncFormatter(lambda v, p: f"{v:g}".replace(".", ","))
C = {"B1": "#4472C4", "B2": "#ED7D31"}
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
H = 16.6722
for m in ["B1", "B2"]:
    d = t[t.model == m].sort_values("fs")
    ax[0].plot(d.fs, d.event_recall_mean, "o-", color=C[m], lw=2, ms=7, label=m)
    k = d.total_false_alarms.values
    lo = chi2.ppf(.025, 2 * k) / 2 / H; hi = chi2.ppf(.975, 2 * k + 2) / 2 / H
    ax[1].errorbar(d.fs, k / H, yerr=[k / H - lo, hi - k / H], fmt="s-", color=C[m], lw=2, ms=6, capsize=4, label=m)
    ax[2].plot(d.fs, d.precision_mean, "^-", color=C[m], lw=2, ms=7, label=m)
for a in ax:
    a.set_xscale("log"); a.set_xticks([10, 20, 25, 50, 100]); a.xaxis.set_major_formatter(dec)
    a.xaxis.set_minor_formatter(FuncFormatter(lambda v, p: "")); a.yaxis.set_major_formatter(dec)
    a.set_xlabel("Tần số lấy mẫu (Hz, thang log)"); a.legend(fontsize=9)
    a.axvline(50, color="grey", ls=":", lw=1)
ax[0].set_ylim(0.97, 1.0); ax[0].set_ylabel("Độ nhạy mức sự kiện"); ax[0].set_title("(a) Độ nhạy mức sự kiện")
ax[1].set_ylim(0, 6.2); ax[1].set_ylabel("Cảnh báo sai mỗi giờ"); ax[1].set_title("(b) Cảnh báo sai mỗi giờ (KTC 95 %)")
ax[2].set_ylim(0.5, 1.0); ax[2].set_ylabel("Precision mức cửa sổ"); ax[2].set_title("(c) Precision mức cửa sổ")
fig.tight_layout(); fig.savefig(out, dpi=200)
