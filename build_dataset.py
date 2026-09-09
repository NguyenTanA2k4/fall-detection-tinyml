"""Cat cua so toan bo SisFall, luu ra .npz."""
import sys, time
from pathlib import Path
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.parse_sisfall import parse_filename, read_trial
from data.windowing import downsample, make_windows

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS_IN = cfg["sampling"]["original_hz"]
FS = cfg["sampling"]["target_hz"]
FACTOR = FS_IN // FS
WIN = int(cfg["window"]["seconds"] * FS)
HOP = int(WIN * (1 - cfg["window"]["overlap"]))
MARGIN = int(cfg["window"]["label_margin_s"] * FS)
ROOT = Path(cfg["data"]["root"])
OUT = Path(cfg["data"]["out_dir"]); OUT.mkdir(parents=True, exist_ok=True)

print(f"Cau hinh: {FS} Hz | cua so {WIN} mau | buoc {HOP} | bien nhan {MARGIN} mau")

files = []
for p in ROOT.rglob("*.txt"):
    m = parse_filename(p)
    if m:
        m["path"] = p
        files.append(m)
print(f"Tim thay {len(files)} tep\n")

Xs, ys, subs, acts, trials, wpos = [], [], [], [], [], []
t0 = time.time()
for i, m in enumerate(files, 1):
    if i % 300 == 0:
        print(f"  {i}/{len(files)}  ({time.time()-t0:.0f}s)")
    d = read_trial(m["path"])
    if len(d) < FS_IN:
        continue
    acc = downsample(d[:, 0:3], FACTOR)
    X, y, pos = make_windows(acc, WIN, HOP, m["label"] == 1, MARGIN, FS)
    if len(X) == 0:
        continue
    Xs.append(X); ys.append(y); wpos.append(pos)
    subs.append(np.full(len(X), m["subject"]))
    acts.append(np.full(len(X), m["activity"]))
    trials.append(np.full(len(X), f'{m["activity"]}_{m["subject"]}_{m["trial"]}'))

X = np.concatenate(Xs); y = np.concatenate(ys)
subject = np.concatenate(subs); activity = np.concatenate(acts)
trial_id = np.concatenate(trials); win_start = np.concatenate(wpos)

out = OUT / f"sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz"
np.savez_compressed(out, X=X, y=y, subject=subject,
                    activity=activity, trial_id=trial_id, win_start=win_start)

print("\n" + "=" * 60)
print(f"Tong cua so      : {len(X):,}")
print(f"Cua so duong     : {int(y.sum()):,} ({y.mean()*100:.2f}%)")
print(f"Mat can bang     : 1 : {(len(y)-y.sum())/max(y.sum(),1):.1f}")
print(f"Shape X          : {X.shape}")
print(f"Bo nho .npz      : {out.stat().st_size/1024/1024:.1f} MB")
print(f"So doi tuong     : {len(np.unique(subject))}")
print(f"Thoi gian        : {time.time()-t0:.0f}s")
print(f"Da luu           : {out}")
print("=" * 60)