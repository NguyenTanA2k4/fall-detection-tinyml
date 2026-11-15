"""
Mo phong kien truc suy luan phan tang. Kiem chung gia thuyet H1 va H2.

  - Tang 1 (bo loc): 3 phuong an, chay tren MOI cua so
  - Tang 2 (phan loai): B1 luong tu hoa INT8, CHI chay khi tang 1 bao hieu

Hai cach huan luyen tang 2, so sanh doi chung:
  - Mac dinh      : huan luyen tren cac cua so LOT QUA tang 1 tai diem hieu chuan
  - --tier2_full  : huan luyen tren TOAN BO du lieu nhu binh thuong

Cach chay:
    python run_cascade.py --folds 3
    python run_cascade.py --folds 3 --tier2_full
"""
import sys, time, argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.splits import loso_folds, pick_val_subjects, assert_no_leakage
from models.cnn import build_cnn1d, build_ds_cnn
from train_utils import normalize, compile_and_fit
from metrics import window_metrics, event_metrics
from optimize.quantize import convert_int8_full, tflite_predict, arena_size_bytes

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, default=3)
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--thr2", type=float, default=0.5)
ap.add_argument("--calib_sens", type=float, default=0.99)
ap.add_argument("--tier1", default="all",
                choices=["all", "nguong", "dscnn_nho", "dscnn"])
ap.add_argument("--tier2_full", action="store_true",
                help="Huan luyen tang 2 tren TOAN BO du lieu thay vi du lieu da loc")
args = ap.parse_args()

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS = cfg["sampling"]["target_hz"]
WIN = int(cfg["window"]["seconds"] * FS)
MARGIN = int(cfg["window"]["label_margin_s"] * FS)

d = np.load(f"data/processed/sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz",
            allow_pickle=True)
X, y = d["X"], d["y"]
subject, trial_id = d["subject"], d["trial_id"]

PEAK = np.sqrt((X ** 2).sum(axis=2)).max(axis=1)

TIER1 = ["nguong", "dscnn_nho", "dscnn"] if args.tier1 == "all" else [args.tier1]
COST_REF = {"nguong": 300}

MODE = ("tang 2 huan luyen tren TOAN BO du lieu" if args.tier2_full
        else "tang 2 huan luyen tren du lieu DA LOC")
print(f"\nChe do: {MODE}\n")


def macs_conv1d(model):
    """So phep nhan cong. SeparableConv1D KHONG ke thua Conv1D trong Keras,
    nen phai kiem tra truoc; ban cu bo sot toan bo lop tach kenh."""
    tot = 0
    for l in model.layers:
        if isinstance(l, tf.keras.layers.SeparableConv1D):
            k = l.kernel_size[0]
            oL, oC = l.output_shape[1], l.output_shape[2]
            iC = l.input_shape[2]
            dm = l.depth_multiplier
            tot += oL * (k * iC * dm + iC * dm * oC)
        elif isinstance(l, tf.keras.layers.Conv1D):
            k = l.kernel_size[0]
            oL, oC = l.output_shape[1], l.output_shape[2]
            iC = l.input_shape[2]
            tot += oL * k * iC * oC
        elif isinstance(l, tf.keras.layers.Dense):
            tot += l.input_shape[-1] * l.units
    return tot


def build_tier1(name, input_shape):
    if name == "dscnn_nho":
        return build_ds_cnn(input_shape, n_filters=(8, 16, 16))
    if name == "dscnn":
        return build_ds_cnn(input_shape, n_filters=(16, 32, 32))
    return None


def tier1_grid(name):
    if name == "nguong":
        return np.arange(1.2, 6.0, 0.05)
    return np.linspace(0.005, 0.95, 60)


def pick_calib(scores, yy, target_sens):
    pos = scores[yy == 1]
    if len(pos) == 0:
        return float(scores.min())
    return float(np.quantile(pos, 1 - target_sens))


rows, cost_info, data_info, t0 = [], {}, [], time.time()
folds = list(loso_folds(subject, "SA"))[:args.folds]

for fi, (held, tr, te) in enumerate(folds, 1):
    assert_no_leakage(subject, tr, te, trial_id, name=held)
    val_subs = pick_val_subjects(subject[tr], cfg["split"]["n_val_subjects"],
                                 args.seed)
    val = np.isin(subject, list(val_subs)) & tr
    fit = tr & ~val

    Xtr, (Xva, Xte), _ = normalize(X[fit], [X[val], X[te]])

    for t1 in TIER1:
        # ---------- 1. Diem so tang 1 ----------
        if t1 == "nguong":
            s_fit, s_va, s_te = PEAK[fit], PEAK[val], PEAK[te]
            cost1, arena1 = COST_REF["nguong"], 0.0
        else:
            m1 = build_tier1(t1, (WIN, 3))
            m1 = compile_and_fit(m1, Xtr, y[fit], Xva, y[val],
                                 epochs=args.epochs, bs=args.bs, seed=args.seed)
            cost1 = macs_conv1d(m1)
            b1blob = convert_int8_full(m1, Xtr, y[fit], seed=args.seed)
            arena1 = arena_size_bytes(b1blob) / 1024
            s_fit = tflite_predict(b1blob, Xtr)
            s_va = tflite_predict(b1blob, Xva)
            s_te = tflite_predict(b1blob, Xte)
            tf.keras.backend.clear_session()

        # ---------- 2. Diem hieu chuan ----------
        calib = pick_calib(s_va, y[val], args.calib_sens)
        keep_fit = s_fit >= calib
        keep_va = s_va >= calib

        n_keep = int(keep_fit.sum())
        n_pos_keep = int(y[fit][keep_fit].sum())
        pct = keep_fit.mean() * 100
        print(f"    [{held}/{t1}] calib = {calib:.4f} | "
              f"lot qua tang 1: {n_keep:,} cua so ({pct:.1f} % du lieu goc), "
              f"{n_pos_keep:,} duong")
        data_info.append({"fold": held, "tier1": t1, "calib": calib,
                          "n_keep": n_keep, "n_pos_keep": n_pos_keep,
                          "pct_keep": pct, "n_full": int(fit.sum()),
                          "n_pos_full": int(y[fit].sum())})

        if (not args.tier2_full) and (n_keep < 200 or n_pos_keep < 20):
            print("      -> qua it du lieu sau loc, bo qua cau hinh nay")
            continue

        # ---------- 3. Huan luyen tang 2 ----------
        if args.tier2_full:
            Xf, yf, Xv2, yv2 = Xtr, y[fit], Xva, y[val]
        else:
            Xf, yf = Xtr[keep_fit], y[fit][keep_fit]
            Xv2, yv2 = Xva[keep_va], y[val][keep_va]

        m2 = build_cnn1d((WIN, 3))
        m2 = compile_and_fit(m2, Xf, yf, Xv2, yv2,
                             epochs=args.epochs, bs=args.bs, seed=args.seed)
        cost2 = macs_conv1d(m2)
        b2blob = convert_int8_full(m2, Xf, yf, seed=args.seed)
        arena2 = arena_size_bytes(b2blob) / 1024
        p2_te = tflite_predict(b2blob, Xte)
        tf.keras.backend.clear_session()

        cost_info[t1] = {"cost_tier1": cost1, "cost_tier2": cost2,
                         "arena_tier1_kb": arena1, "arena_tier2_kb": arena2}

        # ---------- 4. Quet diem lam viec ----------
        yte = y[te]
        for op in tier1_grid(t1):
            fired = s_te >= op
            pred = np.zeros(len(yte), dtype=int)
            pred[fired] = (p2_te[fired] >= args.thr2).astype(int)

            wm = window_metrics(yte, pred)
            em = event_metrics(yte, pred, trial_id[te])
            act = float(fired.mean())
            t1_sens = float(fired[yte == 1].mean()) if (yte == 1).any() else np.nan

            rows.append({
                "fold": held, "tier1": t1, "op": float(op),
                "activation_rate": act, "tier1_sensitivity": t1_sens,
                "sys_sensitivity": wm["sensitivity"],
                "sys_specificity": wm["specificity"],
                "sys_precision": wm["precision"],
                "sys_f1": wm["f1"],
                "event_sens": em["event_sensitivity"],
                "cost_avg": cost1 + cost2 * act,
                "cost_lientuc": cost2,
                "calib": calib,
                "tier2_full": bool(args.tier2_full),
            })

        print(f"[{fi}/{len(folds)}] {held} | {t1} xong | {time.time()-t0:.0f}s")

res = pd.DataFrame(rows)
info = pd.DataFrame(data_info)
Path("results").mkdir(exist_ok=True)
suffix = "_tier2full" if args.tier2_full else "_tier2loc"
tag = f"cascade_f{args.folds}_s{args.seed}{suffix}"
res.to_csv(f"results/{tag}.csv", index=False, encoding="utf-8-sig")
info.to_csv(f"results/{tag}_datainfo.csv", index=False, encoding="utf-8-sig")

# ================= Thong ke du lieu tang 2 =================
print("\n" + "=" * 86)
print("MUC DO LOC CUA TANG 1 TAI DIEM HIEU CHUAN (trung binh qua cac vong)")
print("=" * 86)
gi = info.groupby("tier1").mean(numeric_only=True)
for t1 in TIER1:
    if t1 not in gi.index:
        continue
    r = gi.loc[t1]
    print(f"  {t1:12s}: {r.n_keep:9,.0f} cua so ({r.pct_keep:5.1f} %), "
          f"{r.n_pos_keep:6,.0f} duong   "
          f"| toan bo: {r.n_full:,.0f} cua so, {r.n_pos_full:,.0f} duong")
if args.tier2_full:
    print("\n  Che do --tier2_full: tang 2 huan luyen tren TOAN BO du lieu.")
    print("  Cot ben trai chi de tham khao ve muc do loc cua tang 1.")

# ================= Tong hop =================
print("\n" + "=" * 86)
print(f"KIEN TRUC PHAN TANG — {len(folds)} vong LOSO | {MODE}")
print("=" * 86)

summary = []
for t1 in TIER1:
    sub = res[res.tier1 == t1]
    if not len(sub):
        continue
    g = sub.groupby("op").mean(numeric_only=True).reset_index()
    ci = cost_info.get(t1, {})

    print(f"\n--- Tang 1 = {t1} ---")
    print(f"  Chi phi: tang 1 = {ci.get('cost_tier1',0):,} MAC | "
          f"tang 2 = {ci.get('cost_tier2',0):,} MAC")
    print(f"  Arena  : tang 1 = {ci.get('arena_tier1_kb',0):.1f} KB | "
          f"tang 2 = {ci.get('arena_tier2_kb',0):.1f} KB")

    best = g[g.sys_sensitivity >= g.sys_sensitivity.max() - 0.005]
    best = best.loc[best.cost_avg.idxmin()]
    giam = best.cost_lientuc / best.cost_avg
    print("\n  Diem lam viec giu do nhay toi da voi chi phi thap nhat:")
    print(f"    op = {best.op:.3f}")
    print(f"    ti le kich hoat tang 2   : {best.activation_rate*100:5.1f} %")
    print(f"    do nhay tang 1           : {best.tier1_sensitivity:.4f}  <- can tren (H2)")
    print(f"    do nhay he thong         : {best.sys_sensitivity:.4f}")
    print(f"    precision he thong       : {best.sys_precision:.4f}")
    print(f"    do nhay muc su kien      : {best.event_sens:.4f}")
    print(f"    chi phi trung binh       : {best.cost_avg:,.0f} MAC/cua so")
    print(f"    giam so voi chay lien tuc: {giam:.2f} lan  <- H1")

    viol = int((g.sys_sensitivity > g.tier1_sensitivity + 1e-9).sum())
    print(f"\n  H2: so diem lam viec co do nhay he thong VUOT do nhay tang 1 "
          f"= {viol} / {len(g)}")
    if viol == 0:
        print("    -> Dung nhu H2: do nhay tang 1 la can tren tuyet doi")

    summary.append({"tier1": t1, "tier2_full": args.tier2_full, "op": best.op,
                    "activation_rate": best.activation_rate,
                    "tier1_sens": best.tier1_sensitivity,
                    "sys_sens": best.sys_sensitivity,
                    "sys_prec": best.sys_precision,
                    "event_sens": best.event_sens,
                    "cost_avg": best.cost_avg, "giam_lan": giam,
                    "arena_tier1_kb": ci.get("arena_tier1_kb", 0),
                    "arena_tier2_kb": ci.get("arena_tier2_kb", 0),
                    "H2_violations": viol})

pd.DataFrame(summary).to_csv(f"results/{tag}_summary.csv",
                             index=False, encoding="utf-8-sig")

# ================= Hinh =================
COLORS = {"nguong": "#7F7F7F", "dscnn_nho": "#4472C4", "dscnn": "#ED7D31"}
NAMES = {"nguong": "Ngưỡng SMV", "dscnn_nho": "DS-CNN nhỏ",
         "dscnn": "DS-CNN (B2)"}
MODE_VN = ("tầng 2 huấn luyện trên toàn bộ dữ liệu" if args.tier2_full
           else "tầng 2 huấn luyện trên dữ liệu đã lọc")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for t1 in TIER1:
    sub = res[res.tier1 == t1]
    if not len(sub):
        continue
    g = (sub.groupby("op").mean(numeric_only=True).reset_index()
            .sort_values("activation_rate"))
    axes[0].plot(g.activation_rate * 100, g.sys_sensitivity, "-",
                 lw=2, color=COLORS[t1], label=NAMES[t1])
    axes[0].plot(g.activation_rate * 100, g.tier1_sensitivity, "--",
                 lw=1.2, color=COLORS[t1], alpha=0.6)
    axes[1].plot(g.activation_rate * 100, g.sys_precision, "-",
                 lw=2, color=COLORS[t1], label=NAMES[t1])

axes[0].set_xlabel("Tỉ lệ kích hoạt tầng 2 (%)")
axes[0].set_ylabel("Độ nhạy")
axes[0].set_title("Độ nhạy hệ thống (nét liền) và độ nhạy tầng 1 (nét đứt)\n"
                  "Đường liền không bao giờ vượt đường đứt — giả thuyết H2")
axes[0].legend(loc="lower right")

axes[1].set_xlabel("Tỉ lệ kích hoạt tầng 2 (%)")
axes[1].set_ylabel("Precision hệ thống")
axes[1].set_title("Precision theo tỉ lệ kích hoạt")
axes[1].legend(loc="lower right")

fig.suptitle(f"Kiến trúc phân tầng — {MODE_VN}", fontsize=11)
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig(f"figures/h7_phantang{suffix}.png", dpi=160)
plt.close(fig)

print(f"\nDa luu results/{tag}.csv, _summary.csv, _datainfo.csv va "
      f"figures/h7_phantang{suffix}.png ({time.time()-t0:.0f}s)")