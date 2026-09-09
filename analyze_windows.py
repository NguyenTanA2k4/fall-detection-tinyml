"""
Phan tich de chot tham so cat cua so va gan nhan.
Tra loi 3 cau hoi:
  1. Su kien nga keo dai bao lau?
  2. Voi moi cau hinh cua so, ti le mau duong la bao nhieu?
  3. Moi cau hinh chiem bao nhieu RAM tren MCU?
"""
import sys, random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.parse_sisfall import parse_filename, read_trial, smv

ROOT = Path("data/raw/SisFall_dataset/SisFall_dataset")
FS = 200
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)
random.seed(42)

# ---------- Gom danh sach file ----------
falls, adls = [], []
for p in ROOT.rglob("*.txt"):
    m = parse_filename(p)
    if m is None:
        continue
    (falls if m["label"] == 1 else adls).append((p, m))

print(f"Tim thay {len(falls)} file nga, {len(adls)} file ADL")

# ---------- CAU HOI 1: su kien nga keo dai bao lau ----------
print("\n" + "=" * 68)
print("CAU HOI 1: THOI LUONG SU KIEN NGA")
print("=" * 68)

SAMPLE_N = 400
sub = random.sample(falls, min(SAMPLE_N, len(falls)))

durations, peak_pos = [], []
for p, m in sub:
    d = read_trial(p)
    if len(d) < FS:
        continue
    mag = smv(d[:, 0:3])
    pk = int(np.argmax(mag))
    # Nguong: SMV lech khoi 1g qua 0.5g -> coi la dang trong su kien
    active = np.abs(mag - 1.0) > 0.5
    # Tim doan lien tuc chua dinh
    i = pk
    while i > 0 and active[i - 1]:
        i -= 1
    j = pk
    while j < len(active) - 1 and active[j + 1]:
        j += 1
    durations.append((j - i) / FS)
    peak_pos.append(pk / len(mag))

durations = np.array(durations)
print(f"Phan tich tren {len(durations)} file nga (mau ngau nhien)")
for q in [50, 75, 90, 95, 99]:
    print(f"  Phan vi {q:2d}% : {np.percentile(durations, q):.2f} s")
print(f"  Trung binh   : {durations.mean():.2f} s")
print(f"  Dai nhat     : {durations.max():.2f} s")
print(f"\nVi tri dinh trung binh trong file: {np.mean(peak_pos)*100:.0f}% do dai")

# ---------- CAU HOI 2: ti le mau duong theo cau hinh ----------
print("\n" + "=" * 68)
print("CAU HOI 2: TI LE MAU DUONG THEO CAU HINH")
print("=" * 68)

CONFIGS = []
for hz in [50, 100]:
    for win_s in [1.5, 2.0, 3.0]:
        for margin_s in [0.5, 1.0]:
            CONFIGS.append((hz, win_s, margin_s))

SUB_F = random.sample(falls, 120)
SUB_A = random.sample(adls, 180)

rows = []
for hz, win_s, margin_s in CONFIGS:
    step = FS // hz
    win_len = int(win_s * hz)
    hop = win_len // 2          # chong lan 50%
    pos = neg = 0

    for p, m in SUB_F:
        d = read_trial(p)[::step, 0:3]
        if len(d) < win_len:
            continue
        mag = smv(d)
        pk = int(np.argmax(mag))
        margin = int(margin_s * hz)
        for s in range(0, len(d) - win_len + 1, hop):
            c = s + win_len // 2
            if abs(c - pk) <= margin:
                pos += 1
            else:
                neg += 1

    for p, m in SUB_A:
        d = read_trial(p)[::step, 0:3]
        if len(d) < win_len:
            continue
        neg += len(range(0, len(d) - win_len + 1, hop))

    total = pos + neg
    ratio = pos / total * 100 if total else 0
    ram_kb = win_len * 3 * 4 / 1024          # float32
    ram_int8 = win_len * 3 * 1 / 1024        # int8
    rows.append({
        "Hz": hz, "Cua so (s)": win_s, "Bien nhan (s)": margin_s,
        "So mau (T)": win_len, "Mau duong %": round(ratio, 2),
        "Mat can bang 1:N": round(neg / pos, 1) if pos else None,
        "RAM float32 (KB)": round(ram_kb, 2),
        "RAM int8 (KB)": round(ram_int8, 2),
    })

res = pd.DataFrame(rows)
print(res.to_string(index=False))
res.to_csv("results/khaosat_cauhinh_cuaso.csv", index=False, encoding="utf-8-sig")

# ---------- Hinh ve ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))

ax[0].hist(durations, bins=40, color="#4472C4", edgecolor="white")
for q, c in [(90, "#C00000"), (95, "#ED7D31")]:
    v = np.percentile(durations, q)
    ax[0].axvline(v, color=c, ls="--", lw=1.5, label=f"P{q} = {v:.2f}s")
ax[0].set_xlabel("Thoi luong su kien (s)")
ax[0].set_ylabel("So file")
ax[0].set_title(f"Phan bo thoi luong su kien nga (n={len(durations)})")
ax[0].legend(); ax[0].grid(alpha=0.3)

for hz, mk in [(50, "o"), (100, "s")]:
    d = res[res.Hz == hz]
    ax[1].scatter(d["RAM int8 (KB)"], d["Mau duong %"], s=70, marker=mk,
                  label=f"{hz} Hz")
    for _, r in d.iterrows():
        ax[1].annotate(f"{r['Cua so (s)']}s/{r['Bien nhan (s)']}s",
                       (r["RAM int8 (KB)"], r["Mau duong %"]),
                       fontsize=7, xytext=(4, 4), textcoords="offset points")
ax[1].set_xlabel("RAM cho 1 cua so dau vao, int8 (KB)")
ax[1].set_ylabel("Ti le mau duong (%)")
ax[1].set_title("Danh doi: mat can bang lop vs bo nho")
ax[1].legend(); ax[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig("figures/khaosat_cauhinh_cuaso.png", dpi=150)
print("\nDa luu results/khaosat_cauhinh_cuaso.csv va figures/khaosat_cauhinh_cuaso.png")