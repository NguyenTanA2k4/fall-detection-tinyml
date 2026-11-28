import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
sys.path.insert(0, sys.argv[1] + "/src/data")
from parse_sisfall import read_trial, smv, FS
root = sys.argv[1] + "/data/raw/SisFall_dataset/SisFall_dataset/SA01/"
plt.rcParams.update({"font.family": "DejaVu Sans"})
dec = FuncFormatter(lambda v, p: f"{v:g}".replace(".", ","))
pairs = [("F01_SA01_R01.txt", "Ngã về trước khi đi bộ (F01)"), ("D13_SA01_R01.txt", "Nằm nhanh xuống (D13)"), ("D18_SA01_R01.txt", "Bước hụt khi đi bộ (D18)")]
fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharey=True)
for ax, (f, title) in zip(axes, pairs):
    m = smv(read_trial(root + f)[:, 0:3]); t = np.arange(len(m)) / FS
    ax.plot(t, m, lw=0.8); ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.set_title(f"{title}   |   đỉnh = {m.max():.2f} g".replace(".", ","))
    ax.set_ylabel("SMV (g)"); ax.grid(alpha=.3); ax.yaxis.set_major_formatter(dec); ax.xaxis.set_major_formatter(dec)
    print(f, m.max())
axes[-1].set_xlabel("Thời gian (s)"); fig.tight_layout(); fig.savefig(sys.argv[2], dpi=160)
