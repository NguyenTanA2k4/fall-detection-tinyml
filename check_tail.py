"""Kiem tra duoi phan bo thoi luong su kien."""
import sys, random
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.parse_sisfall import parse_filename, read_trial, smv

ROOT = Path("data/raw/SisFall_dataset/SisFall_dataset")
FS = 200
random.seed(42)

falls = [(p, m) for p in ROOT.rglob("*.txt")
         if (m := parse_filename(p)) and m["label"] == 1]

def event_span(mag, thr=0.4, gap_s=0.30):
    act = np.abs(mag - 1.0) > thr
    gap = int(gap_s * FS)
    pk = int(np.argmax(mag))
    i = pk
    while i > 0:
        j = max(0, i - gap)
        if act[j:i].any():
            i = j + int(np.argmax(act[j:i]))
        else:
            break
    a = i
    i, n = pk, len(act)
    while i < n - 1:
        j = min(n, i + gap)
        if act[i:j].any():
            i = i + np.where(act[i:j])[0][-1] + 1
        else:
            break
    return a, i, (i - a) / FS

sub = random.sample(falls, 400)
rows = []
for p, m in sub:
    d = read_trial(p)
    if len(d) < FS: continue
    a, b, dur = event_span(smv(d[:, 0:3]))
    rows.append({"file": p.name, "activity": m["activity"],
                 "subject": m["subject"], "dur": dur})

df = pd.DataFrame(rows).sort_values("dur", ascending=False)

print("=" * 66)
print("15 FILE CO THOI LUONG DAI NHAT")
print("=" * 66)
print(df.head(15).to_string(index=False))

print("\n" + "=" * 66)
print("THOI LUONG TRUNG VI THEO MA HOAT DONG")
print("=" * 66)
g = (df.groupby("activity")
       .agg(n=("dur", "size"), trung_vi=("dur", "median"),
            p90=("dur", lambda x: np.percentile(x, 90)),
            dai_nhat=("dur", "max"))
       .round(2).sort_values("trung_vi", ascending=False))
print(g.to_string())

print("\n" + "=" * 66)
print("MA HOAT DONG TRONG NHOM 10% DAI NHAT")
print("=" * 66)
thr = np.percentile(df.dur, 90)
tail = df[df.dur >= thr]
print(f"Nguong P90 = {thr:.2f}s, co {len(tail)} file")
for act, n in Counter(tail.activity).most_common():
    tong = int((df.activity == act).sum())
    print(f"  {act}: {n}/{tong} file  ({n/tong*100:.0f}% so file cua ma nay)")

fig, ax = plt.subplots(figsize=(11, 5))
order = g.index.tolist()
data = [df[df.activity == a].dur.values for a in order]
bp = ax.boxplot(data, labels=order, showfliers=True, patch_artist=True)
for b in bp["boxes"]:
    b.set_facecolor("#4472C4"); b.set_alpha(0.6)
ax.axhline(1.0, color="#C00000", ls="--", lw=1, label="1,0 s")
ax.set_ylabel("Thoi luong su kien (s)")
ax.set_xlabel("Ma kieu nga")
ax.set_title("Thoi luong su kien theo tung kieu nga")
ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("figures/thoiluong_theo_kieunga.png", dpi=150)
print("\nDa luu figures/thoiluong_theo_kieunga.png")