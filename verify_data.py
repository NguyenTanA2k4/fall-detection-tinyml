"""Kiểm chứng quy đổi đơn vị và vẽ hình so sánh."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from data.parse_sisfall import read_trial, smv, FS

ROOT = Path('data/raw/SisFall_dataset/SisFall_dataset')
Path('figures').mkdir(exist_ok=True)


def quietest_window(mag, n=FS):
    """Tìm cửa sổ 1 giây có độ biến thiên nhỏ nhất -> gần trạng thái tĩnh."""
    best_i, best_std = 0, np.inf
    for i in range(0, len(mag) - n, 20):
        s = mag[i:i + n].std()
        if s < best_std:
            best_std, best_i = s, i
    return mag[best_i:best_i + n]


print("=" * 60)
print("KIEM CHUNG QUY DOI DON VI")
print("=" * 60)

for f in ['D01_SA01_R01.txt', 'D07_SA01_R01.txt', 'D01_SA02_R01.txt']:
    p = ROOT / f.split('_')[1] / f
    if not p.exists():
        print(f"  Khong tim thay {p}")
        continue
    d = read_trial(p)
    mag = smv(d[:, 0:3])
    q = quietest_window(mag)
    print(f"\n{f}  ({len(d)} mau, {len(d)/FS:.1f}s)")
    print(f"  SMV trung vi toan file : {np.median(mag):.3f} g")
    print(f"  SMV cua so tinh nhat   : {q.mean():.3f} g  <-- can xap xi 1.0")

print("\n" + "=" * 60)
print("SO SANH NGA VA HOAT DONG GAY NHAM")
print("=" * 60)

pairs = [
    ('F01_SA01_R01.txt', 'Nga ve truoc khi di bo (F01)'),
    ('D13_SA01_R01.txt', 'Nam nhanh xuong (D13)'),
    ('D18_SA01_R01.txt', 'Buoc hut khi di bo (D18)'),
]

fig, axes = plt.subplots(len(pairs), 1, figsize=(10, 8), sharey=True)
for ax, (fname, title) in zip(axes, pairs):
    p = ROOT / fname.split('_')[1] / fname
    if not p.exists():
        ax.set_title(f"Khong tim thay {fname}")
        continue
    d = read_trial(p)
    mag = smv(d[:, 0:3])
    t = np.arange(len(mag)) / FS
    ax.plot(t, mag, lw=0.8)
    ax.axhline(1.0, color='gray', ls='--', lw=0.8)
    ax.set_title(f"{title}   |   dinh = {mag.max():.2f} g")
    ax.set_ylabel('SMV (g)')
    ax.grid(alpha=0.3)
    print(f"{fname:20s} dinh SMV = {mag.max():.2f} g")

axes[-1].set_xlabel('Thoi gian (s)')
fig.tight_layout()
fig.savefig('figures/kiem_chung_smv.png', dpi=150)
print("\nDa luu figures/kiem_chung_smv.png")