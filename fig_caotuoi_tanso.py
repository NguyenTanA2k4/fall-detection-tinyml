"""Nhom cao tuoi theo tan so lay mau (doc results/caotuoi_tanso.csv).
    python fig_caotuoi_tanso.py results/caotuoi_tanso.csv figures/caotuoi_tanso.png
"""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.stats import chi2
t = pd.read_csv(sys.argv[1])
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .3, "font.size": 10})
dec = FuncFormatter(lambda v, p: f"{v:g}".replace(".", ","))
C = {"B1": "#4472C4", "B2": "#ED7D31"}
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
for m in ["B1", "B2"]:
    d = t[t.mo_hinh == m].sort_values("tan_so_hz")
    n = d.SE06_phat_hien + d.SE06_bo_sot
    ax[0].plot(d.tan_so_hz, d.SE06_phat_hien, "o-", color=C[m], lw=2, ms=7, label=m)
    k = d.ADL_canh_bao_sai.values; H = d.ADL_gio.values
    lo = np.where(k > 0, chi2.ppf(.025, 2 * k) / 2, 0) / H
    hi = chi2.ppf(.975, 2 * k + 2) / 2 / H
    ax[1].errorbar(d.tan_so_hz, k / H, yerr=[k / H - lo, hi - k / H], fmt="s-", color=C[m],
                   lw=2, ms=6, capsize=4, label=m)
    for x, y, kk in zip(d.tan_so_hz, k / H, k):
        ax[1].annotate(str(int(kk)), (x, y), textcoords="offset points", xytext=(8, -12),
                       fontsize=8, color=C[m])
ax[0].axhline(int(n.iloc[0]), color="grey", ls="--", lw=1)
ax[0].set_ylim(60, 77); ax[0].set_ylabel("Số cú ngã phát hiện trên SE06 (trên 75)")
ax[0].set_title("(a) Phát hiện trên SE06")
ax[1].set_yscale("log"); ax[1].set_ylim(0.1, 50)
ax[1].set_ylabel("Cảnh báo sai mỗi giờ (thang log)")
ax[1].set_title("(b) Cảnh báo sai trên hoạt động thường ngày (KTC 95 %)")
for a in ax:
    a.set_xscale("log"); a.set_xticks([10, 20, 25, 50, 100])
    a.xaxis.set_major_formatter(dec); a.xaxis.set_minor_formatter(FuncFormatter(lambda v, p: ""))
    a.yaxis.set_major_formatter(dec); a.axvline(50, color="grey", ls=":", lw=1)
    a.set_xlabel("Tần số lấy mẫu (Hz, thang log)"); a.legend(fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=200)
