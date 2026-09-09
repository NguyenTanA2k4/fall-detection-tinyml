"""Do lai thoi luong su kien nga, co dung sai khoang trong."""
import sys, random
from pathlib import Path
import numpy as np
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
    """Doan su kien quanh dinh, cho phep ngat quang toi da gap_s giay."""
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

    i = pk
    n = len(act)
    while i < n - 1:
        j = min(n, i + gap)
        if act[i:j].any():
            idx = np.where(act[i:j])[0]
            i = i + idx[-1] + 1
        else:
            break
    b = i
    return a, b, (b - a) / FS

sub = random.sample(falls, 400)
durs = []
for p, m in sub:
    d = read_trial(p)
    if len(d) < FS: continue
    _, _, dur = event_span(smv(d[:, 0:3]))
    durs.append(dur)

durs = np.array(durs)
print(f"Phan tich {len(durs)} file nga")
for q in [50, 75, 90, 95, 99]:
    print(f"  Phan vi {q:2d}% : {np.percentile(durs, q):.2f} s")
print(f"  Trung binh   : {durs.mean():.2f} s")
print(f"  Dai nhat     : {durs.max():.2f} s")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(durs, bins=40, color="#4472C4", edgecolor="white")
for q, c in [(90, "#C00000"), (95, "#ED7D31")]:
    v = np.percentile(durs, q)
    ax.axvline(v, color=c, ls="--", lw=1.5, label=f"P{q} = {v:.2f}s")
ax.set_xlabel("Thoi luong su kien (s)")
ax.set_ylabel("So file")
ax.set_title(f"Phan bo thoi luong su kien nga (n={len(durs)})")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/thoiluong_sukien.png", dpi=150)
print("\nDa luu figures/thoiluong_sukien.png")