"""Thong ke phan bo du lieu SisFall."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.parse_sisfall import parse_filename

ROOT = Path("data/raw/SisFall_dataset/SisFall_dataset")
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

records = []
for p in ROOT.rglob("*.txt"):
    meta = parse_filename(p)
    if meta is None:
        continue
    meta["path"] = str(p)
    records.append(meta)

df = pd.DataFrame(records)
print("=" * 70)
print(f"TONG SO FILE DU LIEU HOP LE: {len(df)}")
print("=" * 70)

n_fall = int((df.label == 1).sum())
n_adl = int((df.label == 0).sum())
print(f"\nFile te nga (F)               : {n_fall}")
print(f"File hoat dong thuong ngay (D): {n_adl}")
print(f"Ti le F:D                     : 1 : {n_adl/n_fall:.2f}")

by_subj = (df.groupby(["group", "subject"])
             .agg(tong_file=("label", "size"), file_nga=("label", "sum"))
             .reset_index())
by_subj["file_adl"] = by_subj.tong_file - by_subj.file_nga
by_subj["so_ma_hoatdong"] = (df.groupby(["group", "subject"])["activity"]
                               .nunique().values)
by_subj = by_subj.sort_values(["group", "subject"])
by_subj.to_csv("results/thongke_theo_doituong.csv", index=False, encoding="utf-8-sig")

print("\n" + "-" * 70)
print("THEO NHOM DOI TUONG")
print("-" * 70)
print(by_subj.groupby("group").agg(
    so_doituong=("subject", "size"),
    tong_file=("tong_file", "sum"),
    tong_file_nga=("file_nga", "sum"),
).to_string())

print("\nDoi tuong CO du lieu te nga:")
for _, r in by_subj[by_subj.file_nga > 0].iterrows():
    print(f"   {r.subject} ({r.group}) : {int(r.file_nga)} file nga")
print(f"\nSo doi tuong KHONG co du lieu te nga: "
      f"{int((by_subj.file_nga == 0).sum())} / {len(by_subj)}")

by_act = (df.groupby("activity")
            .agg(tong_file=("subject", "size"), so_doituong=("subject", "nunique"))
            .reset_index().sort_values("activity"))
piv = df.pivot_table(index="activity", columns="group",
                     values="subject", aggfunc="nunique", fill_value=0)
by_act = by_act.merge(piv, on="activity", how="left")
by_act.to_csv("results/thongke_theo_hoatdong.csv", index=False, encoding="utf-8-sig")

print("\n" + "-" * 70)
print("MA HOAT DONG MA NHOM CAO TUOI KHONG THUC HIEN")
print("-" * 70)
missing = by_act[(by_act.get("elderly", 0) == 0) & (by_act.get("young", 0) > 0)]
for _, r in missing.iterrows():
    print(f"   {r.activity}: {int(r['young'])} doi tuong tre, 0 doi tuong cao tuoi")
missing.to_csv("results/thieu_hoatdong_nhom_caotuoi.csv", index=False, encoding="utf-8-sig")

print("\nMa hoat dong co it doi tuong cao tuoi (<= 10):")
for _, r in by_act[(by_act.get("elderly", 0) > 0) &
                   (by_act.get("elderly", 0) <= 10)].sort_values("elderly").iterrows():
    print(f"   {r.activity}: {int(r['elderly'])}/15 doi tuong cao tuoi")

fig, ax = plt.subplots(2, 1, figsize=(13, 8))
sa = by_subj[by_subj.group == "young"]
x = np.arange(len(by_subj))
ax[0].bar(x, by_subj.file_adl, label="ADL", color="#4472C4")
ax[0].bar(x, by_subj.file_nga, bottom=by_subj.file_adl, label="Fall", color="#C00000")
ax[0].set_xticks(x); ax[0].set_xticklabels(by_subj.subject, rotation=90, fontsize=7)
ax[0].axvline(len(sa) - 0.5, color="black", ls="--", lw=1)
ax[0].set_ylabel("So file"); ax[0].set_title("Phan bo so file theo doi tuong")
ax[0].legend(); ax[0].grid(axis="y", alpha=0.3)

acts = by_act.activity.tolist(); xa = np.arange(len(acts)); w = 0.4
ax[1].bar(xa - w/2, by_act.get("young", 0), w, label="young (23)", color="#4472C4")
ax[1].bar(xa + w/2, by_act.get("elderly", 0), w, label="elderly (15)", color="#ED7D31")
ax[1].set_xticks(xa); ax[1].set_xticklabels(acts, rotation=90, fontsize=7)
ax[1].set_ylabel("So doi tuong"); ax[1].set_title("So doi tuong thuc hien tung ma hoat dong")
ax[1].legend(); ax[1].grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig("figures/phan_bo_du_lieu.png", dpi=150)
print("\nDa luu 3 file CSV trong results/ va figures/phan_bo_du_lieu.png")