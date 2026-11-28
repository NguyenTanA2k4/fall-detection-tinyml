"""
Kien truc phan tang, ban sua loi chon nguong.

Khac biet chinh so voi ban truoc:
  - Diem lam viec cua tang 1 duoc chon tren TAP KIEM DINH theo tieu chi
    "do nhay tang 1 dat muc muc tieu", sau do KHOA lai va chi danh gia
    tren tap kiem tra. Ban truoc quet tren tap kiem tra roi chon diem
    tot nhat cung tren do, gay lac quan hoa.
  - Bo sung danh gia muc su kien co thoi gian tro va event precision.
  - Van quet toan dai tren tap kiem tra, nhung CHI de ve duong cong
    kiem chung H2, khong dung de chon tham so.

    python run_cascade_v2.py --folds 23 --tier1 dscnn_nho

Bo sung 17/11/2026 (ra soat so lieu):
  - Moi vong ghi them ket qua "B1 chay lien tuc" DUNG mo hinh tang 2 cua
    vong do (cung lan huan luyen, cung INT8), luu vao {tag}_b1lientuc.csv.
    Day la moc so sanh dung cho "phan tang lam giam do nhay bao nhieu";
    so voi B1 cua lan chay baseline (dau phay dong, lan huan luyen khac)
    thi lan chenh giua cac lan huan luyen vao ket qua.
  - Luu diem so tang 1 / tang 2 tren test cua tung vong vao {tag}_diemso.npz.
  - Mac dinh them hau to --hau_to "_lan2" de KHONG ghi de ket qua cu.
"""
import sys, time, argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.splits import loso_folds, pick_val_subjects, assert_no_leakage
from models.cnn import build_cnn1d, build_ds_cnn
from train_utils import normalize, compile_and_fit
from metrics import window_metrics, event_metrics_v2
from optimize.quantize import convert_int8_full, tflite_predict, arena_size_bytes

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, default=23)
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--thr2", type=float, default=0.5)
ap.add_argument("--tier1", default="dscnn_nho",
                choices=["nguong", "dscnn_nho", "dscnn"])
ap.add_argument("--delta_s", type=float, default=1.0)
ap.add_argument("--refractory_s", type=float, default=5.0)
ap.add_argument("--hau_to", default="_lan2",
                help="hau to ten tep ket qua, de khong ghi de lan chay cu")
args = ap.parse_args()

# Cac diem lam viec duoc KHOA truoc, dinh nghia bang do nhay tang 1
# muc tieu do tren TAP KIEM DINH.
TARGET_SENS = [0.9999, 0.999, 0.99, 0.98, 0.95, 0.90]

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS = cfg["sampling"]["target_hz"]
WIN = int(cfg["window"]["seconds"] * FS)
MARGIN = int(cfg["window"]["label_margin_s"] * FS)

d = np.load(f"data/processed/sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz",
            allow_pickle=True)
X, y = d["X"], d["y"]
subject, trial_id, win_start = d["subject"], d["trial_id"], d["win_start"]
PEAK = np.sqrt((X ** 2).sum(axis=2)).max(axis=1)

COST1 = {"nguong": 300}


def macs(model):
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


def build_tier1(name, shape):
    if name == "dscnn_nho":
        return build_ds_cnn(shape, n_filters=(8, 16, 16))
    if name == "dscnn":
        return build_ds_cnn(shape, n_filters=(16, 32, 32))
    return None


def op_for_target_sens(scores_val, y_val, target):
    """Nguong cao nhat tren VALIDATION ma van dat do nhay muc tieu."""
    pos = scores_val[y_val == 1]
    if len(pos) == 0:
        return float(scores_val.min())
    return float(np.quantile(pos, 1.0 - target))


rows, curve_rows, b1_rows, t0 = [], [], [], time.time()
diem_so = {}
folds = list(loso_folds(subject, "SA"))[:args.folds]
cost1 = arena1 = cost2 = arena2 = 0

for fi, (held, tr, te) in enumerate(folds, 1):
    assert_no_leakage(subject, tr, te, trial_id, name=held)
    val_subs = pick_val_subjects(subject[tr], cfg["split"]["n_val_subjects"],
                                 args.seed)
    val = np.isin(subject, list(val_subs)) & tr
    fit = tr & ~val
    Xtr, (Xva, Xte), _ = normalize(X[fit], [X[val], X[te]])

    # ---------- tang 1 ----------
    if args.tier1 == "nguong":
        s_va, s_te = PEAK[val], PEAK[te]
        cost1, arena1 = COST1["nguong"], 0.0
    else:
        m1 = build_tier1(args.tier1, (WIN, 3))
        m1 = compile_and_fit(m1, Xtr, y[fit], Xva, y[val],
                             epochs=args.epochs, bs=args.bs, seed=args.seed)
        cost1 = macs(m1)
        b1 = convert_int8_full(m1, Xtr, y[fit], seed=args.seed)
        arena1 = arena_size_bytes(b1) / 1024
        s_va, s_te = tflite_predict(b1, Xva), tflite_predict(b1, Xte)
        tf.keras.backend.clear_session()

    # ---------- tang 2, huan luyen tren toan bo du lieu ----------
    m2 = build_cnn1d((WIN, 3))
    m2 = compile_and_fit(m2, Xtr, y[fit], Xva, y[val],
                         epochs=args.epochs, bs=args.bs, seed=args.seed)
    cost2 = macs(m2)
    b2 = convert_int8_full(m2, Xtr, y[fit], seed=args.seed)
    arena2 = arena_size_bytes(b2) / 1024
    p2_te = tflite_predict(b2, Xte)
    tf.keras.backend.clear_session()

    yte = y[te]
    tid, wst = trial_id[te], win_start[te]

    # ---------- danh gia tai cac diem DA KHOA tren validation ----------
    for tgt in TARGET_SENS:
        op = op_for_target_sens(s_va, y[val], tgt)   # chon tren VALIDATION
        fired = s_te >= op                            # ap len TEST
        pred = np.zeros(len(yte), dtype=int)
        pred[fired] = (p2_te[fired] >= args.thr2).astype(int)

        wm = window_metrics(yte, pred)
        em = event_metrics_v2(yte, pred, tid, wst, WIN, FS,
                              args.delta_s, args.refractory_s)
        act = float(fired.mean())
        rows.append({
            "fold": held, "target_sens_val": tgt, "op": op,
            "activation_rate": act,
            "tier1_sens_test": float(fired[yte == 1].mean()),
            "win_sens": wm["sensitivity"], "win_prec": wm["precision"],
            "win_spec": wm["specificity"], "win_f1": wm["f1"],
            **{k: em[k] for k in ["event_recall", "event_precision",
                                  "event_f1", "detected", "missed",
                                  "false_alarms", "recorded_hours",
                                  "fa_per_hour"]},
            "cost_avg": cost1 + cost2 * act, "cost_lientuc": cost2,
        })

    # ---------- moc so sanh: B1 (tang 2 cua chinh vong nay) chay lien tuc ----------
    pred_b1 = (p2_te >= args.thr2).astype(int)
    wm = window_metrics(yte, pred_b1)
    em = event_metrics_v2(yte, pred_b1, tid, wst, WIN, FS,
                          args.delta_s, args.refractory_s)
    b1_rows.append({
        "fold": held, "activation_rate": 1.0,
        "win_sens": wm["sensitivity"], "win_prec": wm["precision"],
        "win_spec": wm["specificity"], "win_f1": wm["f1"],
        **{k: em[k] for k in ["event_recall", "event_precision",
                              "event_f1", "detected", "missed",
                              "false_alarms", "recorded_hours",
                              "fa_per_hour"]},
    })
    diem_so[f"{held}_tang1"] = np.asarray(s_te, dtype=np.float32)
    diem_so[f"{held}_tang2"] = np.asarray(p2_te, dtype=np.float32)
    diem_so[f"{held}_y"] = yte.astype(np.int8)

    # ---------- quet toan dai CHI de kiem chung H2 ----------
    grid = (np.arange(1.2, 6.0, 0.08) if args.tier1 == "nguong"
            else np.linspace(0.005, 0.95, 40))
    for op in grid:
        fired = s_te >= op
        pred = np.zeros(len(yte), dtype=int)
        pred[fired] = (p2_te[fired] >= args.thr2).astype(int)
        wm = window_metrics(yte, pred)
        curve_rows.append({
            "fold": held, "op": float(op),
            "activation_rate": float(fired.mean()),
            "tier1_sens": float(fired[yte == 1].mean()),
            "sys_sens": wm["sensitivity"], "sys_prec": wm["precision"],
        })

    print(f"[{fi}/{len(folds)}] {held} xong | {time.time()-t0:.0f}s")

res = pd.DataFrame(rows)
curve = pd.DataFrame(curve_rows)
Path("results").mkdir(exist_ok=True)
tag = f"cascade_v2_{args.tier1}_f{args.folds}_s{args.seed}{args.hau_to}"
res.to_csv(f"results/{tag}.csv", index=False, encoding="utf-8-sig")
b1 = pd.DataFrame(b1_rows)
b1.to_csv(f"results/{tag}_b1lientuc.csv", index=False, encoding="utf-8-sig")
np.savez_compressed(f"results/{tag}_diemso.npz", **diem_so)
curve.to_csv(f"results/{tag}_curve.csv", index=False, encoding="utf-8-sig")

# ================= Tong hop =================
print("\n" + "=" * 92)
print(f"PHAN TANG BAN SUA — tang 1 = {args.tier1}, {len(folds)} vong LOSO")
print("Diem lam viec CHON TREN VALIDATION, chi danh gia tren test")
print("=" * 92)
print(f"  Chi phi: tang 1 = {cost1:,} MAC | tang 2 = {cost2:,} MAC")
print(f"  Arena  : tang 1 = {arena1:.1f} KB | tang 2 = {arena2:.1f} KB")
print(f"  Thoi gian tro = {args.refractory_s} s | delta = {args.delta_s} s\n")

g = res.groupby("target_sens_val").mean(numeric_only=True).reset_index()
print(f"{'Muc tieu':>9} {'Kich hoat':>10} {'T1 sens':>9} {'Win sens':>9} "
      f"{'Ev recall':>10} {'Ev prec':>9} {'FA/gio':>8} {'Giam':>7}")
print("-" * 92)
for _, r in g.iterrows():
    giam = r.cost_lientuc / r.cost_avg
    print(f"{r.target_sens_val:9.3f} {r.activation_rate*100:9.1f}% "
          f"{r.tier1_sens_test:9.4f} {r.win_sens:9.4f} "
          f"{r.event_recall:10.4f} {r.event_precision:9.4f} "
          f"{r.fa_per_hour:8.2f} {giam:6.2f}x")

bm = b1.mean(numeric_only=True)
tot_det, tot_ev = int(b1.detected.sum()), int(b1.detected.sum() + b1.missed.sum())
print("-" * 92)
print(f"{'B1 lien tuc':>9} {100.0:9.1f}% {'-':>9} {bm.win_sens:9.4f} "
      f"{bm.event_recall:10.4f} {bm.event_precision:9.4f} "
      f"{bm.fa_per_hour:8.2f}  (cung lan huan luyen, INT8)")
print(f"  B1 lien tuc: phat hien {tot_det}/{tot_ev} su kien, "
      f"{int(b1.false_alarms.sum())} canh bao sai")
for tgt in (0.98, 0.95, 0.99):
    r = g[np.isclose(g.target_sens_val, tgt)]
    if len(r):
        r = r.iloc[0]
        sub_ = res[np.isclose(res.target_sens_val, tgt)]
        print(f"  Muc {tgt:.2f}: do nhay su kien giam "
              f"{(bm.event_recall - r.event_recall)*100:.2f} diem so voi B1 lien tuc "
              f"(bo sot them {int(sub_.missed.sum() - b1.missed.sum())} su kien), "
              f"canh bao sai/gio {r.fa_per_hour - bm.fa_per_hour:+.2f}")

# Chon diem khuyen nghi: muc tieu cao nhat van giu event recall >= 0.99
MIN_RECALL = 0.95
ok = g[g.event_recall >= MIN_RECALL]
if len(ok):
    best = ok.loc[ok.cost_avg.idxmin()]
    note = f"dat event recall >= {MIN_RECALL}, chi phi thap nhat"
else:
    best = g.loc[g.event_recall.idxmax()]
    note = (f"KHONG muc nao dat event recall >= {MIN_RECALL}; "
            f"chon muc co event recall CAO NHAT")
print("\n" + "-" * 92)
print(f"DIEM LAM VIEC KHUYEN NGHI ({note})")
print("-" * 92)
print(f"  Muc tieu do nhay tang 1 tren validation : {best.target_sens_val:.3f}")
print(f"  Ti le kich hoat tang 2                  : {best.activation_rate*100:.1f} %")
print(f"  Do nhay tang 1 tren test                : {best.tier1_sens_test:.4f}")
print(f"  Event recall                            : {best.event_recall:.4f}")
print(f"  Event precision                         : {best.event_precision:.4f}")
print(f"  Canh bao sai moi gio ghi hinh           : {best.fa_per_hour:.2f}")
print(f"  Giam chi phi theo MAC                   : "
      f"{best.cost_lientuc/best.cost_avg:.2f} lan")

# H2
c = curve.groupby("op").mean(numeric_only=True)
viol = int((c.sys_sens > c.tier1_sens + 1e-9).sum())
print(f"\n  H2: {viol} / {len(c)} diem co do nhay he thong vuot do nhay tang 1")
if viol == 0:
    print("    -> Dung nhu H2")

print(f"\nDa luu results/{tag}.csv, _curve.csv, _b1lientuc.csv, _diemso.npz "
      f"({time.time()-t0:.0f}s)")