"""Hinh do tre do tren ESP32-S3 theo tan so lay mau (doc results/esp32_measurements/tanso_bench.txt).
    python fig_tanso_dotre.py results/esp32_measurements/tanso_bench.txt figures/tanso_dotre.png
"""
import sys, io, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
L = [l for l in open(sys.argv[1], encoding="utf-8") if l.startswith("TANSO,")]
d = pd.read_csv(io.StringIO("".join(L)),
                names="x,lap,ten,fs,win,mac,tep,arena,tb,mn,mx,golden".split(","))
g = d.groupby(["ten", "fs", "mac"], sort=False).tb.mean().reset_index()
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .3, "font.size": 10})
dec = FuncFormatter(lambda v, p: f"{v:g}".replace(".", ","))
C = {"B1": "#4472C4", "B2": "#ED7D31"}
fam = {"B1": ["b1_10hz", "b1_20hz", "b1_25hz", "tang2_b1", "b1_100hz"],
       "B2": ["b2_10hz", "b2_20hz", "b2_25hz", "b2_doclap", "b2_100hz"]}
fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
for k, (m, names) in enumerate(fam.items(), start=1):
    s = g.set_index("ten").loc[names]
    ax[0].plot(s.fs, s.tb / 1000, "o-", color=C[m], lw=2, ms=7, label=m)
    b, a = np.polyfit(s.mac, s.tb, 1)
    xs = np.linspace(0, s.mac.max() * 1.05, 50)
    ax[k].plot(s.mac / 1e3, s.tb / 1000, "o", color=C[m], ms=7, label=f"{m}, đo trên thiết bị")
    ax[k].plot(xs / 1e3, (a + b * xs) / 1000, "--", color=C[m], lw=1.3,
               label=f"{a/1000:.2f} ms + {b*1000:.1f} ns × số phép tính".replace(".", ","))
    for fs, x, y in zip(s.fs, s.mac / 1e3, s.tb / 1000):
        ax[k].annotate(f"{fs} Hz", (x, y), textcoords="offset points", xytext=(6, -12), fontsize=8)
    ax[k].set_xlim(0, s.mac.max() / 1e3 * 1.08); ax[k].set_ylim(0, s.tb.max() / 1000 * 1.12)
    ax[k].set_xlabel("Số phép nhân cộng (nghìn)"); ax[k].set_ylabel("Độ trễ suy luận (ms)")
    ax[k].set_title(f"({'bc'[k-1]}) {m}: độ trễ theo số phép tính"); ax[k].legend(fontsize=8, loc="upper left")
    ax[k].xaxis.set_major_formatter(dec)
ax[0].set_xscale("log"); ax[0].set_xticks([10, 20, 25, 50, 100])
ax[0].xaxis.set_major_formatter(dec); ax[0].xaxis.set_minor_formatter(FuncFormatter(lambda v, p: ""))
ax[0].axvline(50, color="grey", ls=":", lw=1); ax[0].set_ylim(0, 16.5)
ax[0].set_xlabel("Tần số lấy mẫu (Hz, thang log)"); ax[0].set_ylabel("Độ trễ suy luận (ms)")
ax[0].set_title("(a) Độ trễ đo trên ESP32-S3"); ax[0].legend(fontsize=9)
for a_ in ax:
    a_.yaxis.set_major_formatter(dec)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=200)
