"""
Baseline B0: bo phat hien nguong tren gia toc tong hop.
Vua la mo hinh doi chung, vua la tang 1 cua kien truc phan tang.
Nguong chon tren tap validation (theo doi tuong), danh gia tren tap kiem tra.
"""
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.splits import loso_folds, pick_val_subjects, assert_no_leakage
from metrics import window_metrics, event_metrics, false_alarms_per_day

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS = cfg["sampling"]["target_hz"]
WIN = int(cfg["window"]["seconds"] * FS)
MARGIN = int(cfg["window"]["label_margin_s"] * FS)
HOP_S = cfg["window"]["seconds"] * (1 - cfg["window"]["overlap"])

d = np.load(f"data/processed/sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz",
            allow_pickle=True)
X, y = d["X"], d["y"]
subject, trial_id, activity = d["subject"], d["trial_id"], d["activity"]

# Dac trung duy nhat cua B0: dinh SMV trong cua so
peak_smv = np.sqrt((X ** 2).sum(axis=2)).max(axis=1)
print(f"Da tinh dinh SMV cho {len(peak_smv):,} cua so")
print(f"  Cua so am : trung vi {np.median(peak_smv[y==0]):.2f} g")
print(f"  Cua so duong: trung vi {np.median(peak_smv[y==1]):.2f} g\n")

GRID = np.arange(1.2, 8.0, 0.02)
MIN_SENS = 0.95          # rang buoc do nhay toi thieu khi chon nguong


def sweep(mask):
    """Tra ve list dict theo tung nguong tren tap con."""
    yy, pp = y[mask], peak_smv[mask]
    out = []
    for thr in GRID:
        m = window_metrics(yy, (pp > thr).astype(int))
        m["thr"] = float(thr)
        out.append(m)
    return out


def pick_threshold(val_mask):
    """Nguong cao nhat ma van dat do nhay toi thieu -> it bao dong gia nhat."""
    best = GRID[0]
    for r in sweep(val_mask):
        if r["sensitivity"] >= MIN_SENS:
            best = r["thr"]
    return float(best)


print("=" * 70)
print(f"LOSO 23 VONG LAP  |  nguong chon tren validation, MIN_SENS={MIN_SENS}")
print("=" * 70)

rows = []
t0 = time.time()
for held, tr, te in loso_folds(subject, "SA"):
    assert_no_leakage(subject, tr, te, trial_id, name=held)

    val_subs = pick_val_subjects(subject[tr], cfg["split"]["n_val_subjects"],
                                 cfg["seed"])
    val = np.isin(subject, list(val_subs))
    fit = tr & ~val

    thr = pick_threshold(val)
    pred = (peak_smv > thr).astype(int)

    wm = window_metrics(y[te], pred[te])
    em = event_metrics(y[te], pred[te], trial_id[te])
    rows.append({"subject": held, "thr": thr,
                 **{k: wm[k] for k in
                    ["sensitivity", "specificity", "precision", "f1", "mcc",
                     "tp", "fp", "fn"]},
                 "event_sens": em["event_sensitivity"],
                 "missed_events": em["missed"]})

res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))

print("\n" + "-" * 70)
print("TRUNG BINH QUA 23 VONG LAP")
print("-" * 70)
for c in ["thr", "sensitivity", "specificity", "precision", "f1", "mcc",
          "event_sens"]:
    print(f"  {c:14s}: {res[c].mean():.4f}  (do lech chuan {res[c].std():.4f})")

# ---------- Bao dong gia tren nhom cao tuoi ----------
print("\n" + "=" * 70)
print("BAO DONG GIA TREN NHOM CAO TUOI")
print("=" * 70)
se_neg = np.array([s.startswith("SE") for s in subject]) & (y == 0)
thr_mean = float(res.thr.mean())
fp_se = int((peak_smv[se_neg] > thr_mean).sum())
fa = false_alarms_per_day(fp_se, int(se_neg.sum()), HOP_S)
res_lim = false_alarms_per_day(1, int(se_neg.sum()), HOP_S)
print(f"Nguong trung binh   : {thr_mean:.2f} g")
print(f"Cua so bao sai      : {fp_se:,} / {se_neg.sum():,}")
print(f"Bao dong gia moi ngay: {fa:.1f}")
print(f"Do phan giai phep do : {res_lim:.1f} lan/ngay")

# ---------- Phan tich loi theo ma hoat dong ----------
print("\n" + "=" * 70)
print("TOP MA HOAT DONG GAY BAO DONG SAI (nguong trung binh)")
print("=" * 70)
fp_mask = (peak_smv > thr_mean) & (y == 0)
s = pd.Series(activity[fp_mask]).value_counts()
tot = pd.Series(activity[y == 0]).value_counts()
tbl = pd.DataFrame({"bao_sai": s, "tong": tot}).dropna()
tbl["ti_le_%"] = (tbl.bao_sai / tbl.tong * 100).round(1)
print(tbl.sort_values("ti_le_%", ascending=False).head(10).to_string())

print("\n" + "=" * 70)
print("TI LE BO SOT THEO KIEU NGA")
print("=" * 70)
fn_mask = (peak_smv <= thr_mean) & (y == 1)
s2 = pd.Series(activity[fn_mask]).value_counts()
tot2 = pd.Series(activity[y == 1]).value_counts()
t2 = pd.DataFrame({"bo_sot": s2, "tong": tot2}).fillna(0)
t2["ti_le_%"] = (t2.bo_sot / t2.tong * 100).round(1)
print(t2.sort_values("ti_le_%", ascending=False).head(8).to_string())

# ---------- Duong cong danh doi ----------
all_sa = np.array([s.startswith("SA") for s in subject])
curve = pd.DataFrame(sweep(all_sa))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(curve.thr, curve.sensitivity, label="Sensitivity")
ax[0].plot(curve.thr, curve.specificity, label="Specificity")
ax[0].axvline(thr_mean, color="k", ls="--", lw=1,
              label=f"nguong = {thr_mean:.2f}g")
ax[0].axhline(MIN_SENS, color="#C00000", ls=":", lw=1)
ax[0].set_xlabel("Nguong dinh SMV (g)"); ax[0].set_ylabel("Gia tri")
ax[0].set_title("B0: danh doi theo nguong"); ax[0].legend(); ax[0].grid(alpha=.3)

ax[1].plot(curve.sensitivity, curve.precision)
ax[1].set_xlabel("Sensitivity"); ax[1].set_ylabel("Precision")
ax[1].set_title("B0: Precision - Recall"); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("figures/b0_nguong.png", dpi=150)

Path("results").mkdir(exist_ok=True)
res.to_csv("results/b0_loso.csv", index=False, encoding="utf-8-sig")
json.dump({"model": "B0_threshold", "min_sens": MIN_SENS,
           "thr_mean": thr_mean,
           "sensitivity_mean": float(res.sensitivity.mean()),
           "sensitivity_std": float(res.sensitivity.std()),
           "specificity_mean": float(res.specificity.mean()),
           "f1_mean": float(res.f1.mean()),
           "event_sens_mean": float(res.event_sens.mean()),
           "fa_per_day_elderly": float(fa),
           "fa_resolution": float(res_lim)},
          open("results/b0_summary.json", "w"), indent=2)
print(f"\nDa luu results/b0_loso.csv, results/b0_summary.json, "
      f"figures/b0_nguong.png  ({time.time()-t0:.0f}s)")