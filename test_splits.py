"""Kiem tra giao thuc chia du lieu truoc khi huan luyen."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.splits import (loso_folds, pick_val_subjects, grouped_kfold,
                         assert_no_leakage, check_positive_present)

d = np.load("data/processed/sisfall_50hz_w100_m25.npz", allow_pickle=True)
y, subject, trial_id = d["y"], d["subject"], d["trial_id"]
print(f"Tong cua so: {len(y):,} | duong: {int(y.sum()):,}\n")

# ---- 1. LOSO tren SA ----
print("=" * 66)
print("KIEM TRA LOSO TREN NHOM SA")
print("=" * 66)
n_ok = n_pos = 0
for held, tr, te in loso_folds(subject, "SA"):
    assert_no_leakage(subject, tr, te, trial_id, name=held)
    n_ok += 1
    if check_positive_present(y, te, held):
        n_pos += 1
print(f"{n_ok} vong lap, tat ca deu KHONG ro ri")
print(f"{n_pos}/{n_ok} vong lap co mau duong trong tap kiem tra")

# ---- 2. Neu chay tren ca 38 doi tuong thi sao ----
print("\n" + "=" * 66)
print("DOI CHUNG: LOSO TREN TOAN BO 38 DOI TUONG")
print("=" * 66)
empty = []
for s in sorted(np.unique(subject)):
    te = subject == s
    if y[te].sum() == 0:
        empty.append(s)
print(f"So doi tuong co tap kiem tra KHONG chua mau duong: {len(empty)}/38")
print(f"Danh sach: {', '.join(empty)}")
print("-> Day la ly do khong the chay LOSO tren ca 38 doi tuong")

# ---- 3. Vong lap rieng cho SE06 ----
print("\n" + "=" * 66)
print("VONG LAP RIENG: KIEM TRA KHAI QUAT SANG NGUOI CAO TUOI")
print("=" * 66)
te = subject == "SE06"
tr = np.array([s.startswith("SA") for s in subject])
assert_no_leakage(subject, tr, te, trial_id, name="SE06")
print(f"Huan luyen tren 23 doi tuong SA: {tr.sum():,} cua so, "
      f"{int(y[tr].sum()):,} duong")
print(f"Kiem tra tren SE06          : {te.sum():,} cua so, "
      f"{int(y[te].sum()):,} duong")

# ---- 4. Tap do bao dong gia ----
print("\n" + "=" * 66)
print("TAP DO BAO DONG GIA (nhom cao tuoi, chi mau am)")
print("=" * 66)
se_neg = np.array([s.startswith("SE") for s in subject]) & (y == 0)
print(f"So cua so: {se_neg.sum():,}")
hop_s = 1.0
print(f"Tuong duong {se_neg.sum()*hop_s/3600:.1f} gio du lieu lien tuc")

# ---- 5. Grouped K-fold ----
print("\n" + "=" * 66)
print("GROUPED K-FOLD (giai doan sang loc)")
print("=" * 66)
for i, (grp, tr, te) in enumerate(grouped_kfold(subject, 5, "SA"), 1):
    assert_no_leakage(subject, tr, te, trial_id, name=f"fold{i}")
    print(f"  Fold {i}: {len(grp)} doi tuong ({','.join(grp)}) | "
          f"test {te.sum():,} cua so, {int(y[te].sum())} duong")

# ---- 6. Thu nghiem chia SAI de xac nhan ham bat loi ----
print("\n" + "=" * 66)
print("KIEM CHUNG NGUOC: chia ngau nhien theo cua so PHAI bi bat loi")
print("=" * 66)
rng = np.random.default_rng(0)
idx = rng.permutation(len(y))
tr = np.zeros(len(y), bool); tr[idx[:int(0.8*len(y))]] = True
te = ~tr
try:
    assert_no_leakage(subject, tr, te, trial_id, name="random")
    print("LOI NGHIEM TRONG: ham khong bat duoc ro ri")
except AssertionError as e:
    print(f"Ham bat loi dung nhu mong doi:\n  {e}")