"""
Phan tich loi cua baseline B0.
Tra loi 3 cau hoi:
  1. Vi sao SA23 co do nhay thap bat thuong?
  2. Vi sao nhom nga tu the ngoi bi bo sot nhieu nhat?
  3. Nga khi chay bo khac gi voi chay bo binh thuong?
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / "src"))

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS = cfg["sampling"]["target_hz"]
WIN = int(cfg["window"]["seconds"] * FS)
MARGIN = int(cfg["window"]["label_margin_s"] * FS)
THR = 3.12                      # nguong trung binh tu B0

d = np.load(f"data/processed/sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz",
            allow_pickle=True)
X, y = d["X"], d["y"]
subject, activity, trial_id = d["subject"], d["activity"], d["trial_id"]

peak = np.sqrt((X ** 2).sum(axis=2)).max(axis=1)
pos = y == 1

# ================= CAU HOI 1: SA23 =================
print("=" * 70)
print("CAU HOI 1: SA23 CO GI KHAC BIET?")
print("=" * 70)

sa = np.array([s.startswith("SA") for s in subject])
tbl = []
for s in sorted(np.unique(subject[sa])):
    m = pos & (subject == s)
    tbl.append({"subject": s, "n": int(m.sum()),
                "peak_median": np.median(peak[m]),
                "peak_p10": np.percentile(peak[m], 10),
                "duoi_nguong_%": round((peak[m] <= THR).mean() * 100, 1)})
t = pd.DataFrame(tbl).sort_values("peak_median")
print(t.round(2).to_string(index=False))

others = t[t.subject != "SA23"]
sa23 = t[t.subject == "SA23"].iloc[0]
print(f"\nSA23 : dinh trung vi {sa23.peak_median:.2f} g, "
      f"{sa23['duoi_nguong_%']}% cua so duong duoi nguong")
print(f"22 nguoi con lai: dinh trung vi trung binh "
      f"{others.peak_median.mean():.2f} g "
      f"(thap nhat {others.peak_median.min():.2f}, "
      f"cao nhat {others.peak_median.max():.2f})")
z = (sa23.peak_median - others.peak_median.mean()) / others.peak_median.std()
print(f"Do lech chuan hoa cua SA23 so voi nhom: z = {z:.2f}")

print("\nSA23 - do nhay theo tung kieu nga:")
sub23 = pos & (subject == "SA23")
for a in sorted(np.unique(activity[sub23])):
    m = sub23 & (activity == a)
    print(f"  {a}: {int((peak[m] > THR).sum())}/{int(m.sum())} "
          f"phat hien | dinh trung vi {np.median(peak[m]):.2f} g")

# ================= CAU HOI 2: nga tu the ngoi =================
print("\n" + "=" * 70)
print("CAU HOI 2: DINH GIA TOC THEO TUNG KIEU NGA")
print("=" * 70)

# Nhom theo tu the truoc khi nga (theo mo ta trong Readme)
GROUP = {
    "F01": "dang di bo", "F02": "dang di bo", "F03": "dang di bo",
    "F04": "dang di bo", "F05": "dang chay bo", "F06": "dang di bo",
    "F07": "dang di bo", "F08": "dang dung day", "F09": "dang dung day",
    "F10": "dang ngoi xuong", "F11": "dang ngoi xuong", "F12": "dang ngoi xuong",
    "F13": "dang ngoi", "F14": "dang ngoi", "F15": "dang ngoi",
}

rows = []
for a in sorted({x for x in np.unique(activity) if x.startswith("F")}):
    m = pos & (activity == a)
    rows.append({"ma": a, "nhom": GROUP.get(a, "?"), "n": int(m.sum()),
                 "peak_median": np.median(peak[m]),
                 "bo_sot_%": round((peak[m] <= THR).mean() * 100, 1)})
f = pd.DataFrame(rows).sort_values("peak_median")
print(f.round(2).to_string(index=False))

print("\nTong hop theo tu the truoc khi nga:")
g = (f.groupby("nhom")
       .agg(so_ma=("ma", "size"),
            peak_median=("peak_median", "mean"),
            bo_sot_pct=("bo_sot_%", "mean"))
       .round(2).sort_values("peak_median"))
print(g.to_string())
print("\n-> Tu the cang thap thi dinh gia toc cang nho va cang de bi bo sot")

# ================= CAU HOI 3: F05 vs chay bo =================
print("\n" + "=" * 70)
print("CAU HOI 3: NGA KHI CHAY BO (F05) SO VOI CHAY BO (D03/D04)")
print("=" * 70)

def stats(mask, name):
    p = peak[mask]
    print(f"  {name:28s} n={mask.sum():6,} | "
          f"dinh trung vi {np.median(p):5.2f} g | "
          f"P90 {np.percentile(p, 90):5.2f} g | "
          f"> nguong: {(p > THR).mean()*100:5.1f}%")

stats(pos & (activity == "F05"), "F05 - cua so dinh nga")
stats((y == 0) & (activity == "F05"), "F05 - cua so nen (chay)")
stats(activity == "D03", "D03 - chay bo cham")
stats(activity == "D04", "D04 - chay bo nhanh")

d04 = peak[activity == "D04"]
f05p = peak[pos & (activity == "F05")]
print(f"\nChenh lech dinh trung vi F05 va D04: "
      f"{np.median(f05p) - np.median(d04):.2f} g")
print("-> Chay bo nhanh tao dinh gan bang cu nga, va lap lai lien tuc")
print("   nen dong gop phan lon so bao dong sai")

# ================= Hinh ve =================
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

order = f.sort_values("peak_median").ma.tolist()
data = [peak[pos & (activity == a)] for a in order]
bp = ax[0].boxplot(data, tick_labels=order, patch_artist=True, showfliers=False)
colors = {"dang ngoi": "#C00000", "dang ngoi xuong": "#ED7D31",
          "dang dung day": "#FFC000", "dang di bo": "#4472C4",
          "dang chay bo": "#70AD47"}
for b, a in zip(bp["boxes"], order):
    b.set_facecolor(colors.get(GROUP[a], "gray")); b.set_alpha(.7)
ax[0].axhline(THR, color="k", ls="--", lw=1.2, label=f"nguong B0 = {THR} g")
ax[0].set_ylabel("Dinh SMV cua cua so duong (g)")
ax[0].set_title("Dinh gia toc theo kieu nga")
ax[0].legend(); ax[0].grid(axis="y", alpha=.3)
ax[0].tick_params(axis="x", rotation=90)

subs = sorted(np.unique(subject[sa]))
med = [np.median(peak[pos & (subject == s)]) for s in subs]
cols = ["#C00000" if s == "SA23" else "#4472C4" for s in subs]
ax[1].bar(range(len(subs)), med, color=cols)
ax[1].axhline(THR, color="k", ls="--", lw=1.2, label=f"nguong B0 = {THR} g")
ax[1].set_xticks(range(len(subs)))
ax[1].set_xticklabels(subs, rotation=90, fontsize=7)
ax[1].set_ylabel("Dinh SMV trung vi (g)")
ax[1].set_title("Dinh gia toc trung vi theo doi tuong")
ax[1].legend(); ax[1].grid(axis="y", alpha=.3)

fig.tight_layout()
fig.savefig("figures/b0_phantich_loi.png", dpi=150)

f.to_csv("results/b0_loi_theo_kieunga.csv", index=False, encoding="utf-8-sig")
t.to_csv("results/b0_theo_doituong.csv", index=False, encoding="utf-8-sig")
print("\nDa luu 2 file CSV va figures/b0_phantich_loi.png")