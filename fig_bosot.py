"""So sanh so cu nga bi bo sot: B1 o 10 Hz va phan tang (4 hat giong, nhom SA).
    python fig_bosot.py results figures/bosot_b1_10hz_phantang.png
"""
import sys, numpy as np, pandas as pd, matplotlib
from pathlib import Path
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
R = Path(sys.argv[1])
r8 = pd.read_csv(R / "int8_10hz_loso.csv")
b10 = r8[r8.ban == "INT8"]            # B1 o 10 Hz, ban INT8 (run_int8_10hz.py)
B = pd.concat([pd.read_csv(R / "cascade_v2_dscnn_nho_f23_s42_lan2_b1lientuc.csv").assign(seed=42),
               pd.read_csv(R / "hatgiong_phantang_b1.csv")]).rename(columns={"fold": "subject"})
C = pd.concat([pd.read_csv(R / "cascade_v2_dscnn_nho_f23_s42_lan2.csv").assign(seed=42),
               pd.read_csv(R / "hatgiong_phantang.csv")]).rename(columns={"fold": "subject"})
C = C[np.isclose(C.target_sens_val, 0.98)]
cfgs = [("B1 ở 10 Hz\n(INT8, 3.177 µs)", b10, "#4472C4"),
        ("B1 ở 50 Hz\n(INT8, 8.537 µs)", B, "#7F7F7F"),
        ("Phân tầng 50 Hz\n(INT8, 2.210 µs)", C, "#ED7D31")]
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .3, "font.size": 10})
dec = FuncFormatter(lambda v, p: f"{v:g}".replace(".", ","))
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.8), gridspec_kw={"width_ratios": [0.85, 0.85, 1.4]})
rng = np.random.default_rng(0)
for k, (col, ttl) in enumerate([("missed", "(a) Số cú ngã bị bỏ sót (trên 1.723)"),
                                ("false_alarms", "(b) Số cảnh báo sai (16,67 giờ)")]):
    for i, (lab, d, c) in enumerate(cfgs):
        v = d.groupby("seed")[col].sum()
        ax[k].bar(i, v.mean(), color=c, alpha=.55, width=.65)
        ax[k].scatter(i + rng.uniform(-.12, .12, len(v)), v.values, color=c, edgecolor="black",
                      zorder=3, s=36)
        ax[k].text(i, v.mean() * 0.32, f"TB\n{v.mean():.2f}".replace(".", ","), ha="center",
                   va="center", fontsize=9, fontweight="bold")
    ax[k].set_xticks(range(len(cfgs))); ax[k].set_xticklabels([c[0] for c in cfgs], fontsize=8.5)
    ax[k].set_title(ttl); ax[k].yaxis.set_major_formatter(dec)
m = b10[["seed", "subject", "missed"]].merge(C[["seed", "subject", "missed"]],
                                              on=["seed", "subject"], suffixes=("_10", "_pt"))
s = m.groupby("subject")[["missed_10", "missed_pt"]].sum()
dlt = (s.missed_pt - s.missed_10).sort_values(ascending=False)
ax[2].bar(range(len(dlt)), dlt.values, color=["#ED7D31" if x > 0 else "#4472C4" for x in dlt.values])
ax[2].set_xticks(range(len(dlt))); ax[2].set_xticklabels([x.replace("SA", "") for x in dlt.index], fontsize=8)
ax[2].axhline(0, color="black", lw=.8)
ax[2].set_xlabel("Đối tượng SA bị giữ lại làm tập kiểm tra")
ax[2].set_ylabel("Bỏ sót của phân tầng − bỏ sót của B1 ở 10 Hz")
ax[2].set_title("(c) Chênh lệch theo đối tượng, cộng 4 hạt giống")
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=200)
