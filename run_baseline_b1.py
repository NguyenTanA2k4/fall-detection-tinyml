"""
Baseline B1 / B2: huan luyen va danh gia theo giao thuc LOSO.

Ban cap nhat: dung event_metrics_v2 voi dinh nghia su kien chat hon
(rang buoc vi tri +-delta_s, thoi gian tro, co event precision),
de moi ket qua trong chuong 4 dung chung mot dinh nghia muc su kien.
Van chay song song dinh nghia cu de doi chieu hai cach do.

Vi du chay:
    python run_baseline_b1.py --model B1 --bs 256 --fixed_thr 0.5
    python run_baseline_b1.py --model B2 --bs 256 --fixed_thr 0.5
"""
import sys, json, time, argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.splits import loso_folds, pick_val_subjects, assert_no_leakage
from models.cnn import build_cnn1d, build_ds_cnn
from train_utils import normalize, compile_and_fit, pick_threshold
from metrics import window_metrics, event_metrics, event_metrics_v2

# ------------------------- Tham so dong lenh -------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="B1", choices=["B1", "B2"])
ap.add_argument("--folds", type=int, default=0, help="0 = chay het 23 vong")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--fixed_thr", type=float, default=None,
                help="Neu dat, dung nguong co dinh chung cho moi vong lap")
ap.add_argument("--delta_s", type=float, default=1.0)
ap.add_argument("--refractory_s", type=float, default=5.0)
args = ap.parse_args()

# ------------------------- Cau hinh -------------------------
cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS = cfg["sampling"]["target_hz"]
WIN = int(cfg["window"]["seconds"] * FS)
MARGIN = int(cfg["window"]["label_margin_s"] * FS)
MIN_SENS = 0.95

d = np.load(f"data/processed/sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz",
            allow_pickle=True)
X, y = d["X"], d["y"]
subject, trial_id, win_start = d["subject"], d["trial_id"], d["win_start"]

build = build_cnn1d if args.model == "B1" else build_ds_cnn

tmp = build((WIN, 3))
n_par = tmp.count_params()
print(f"\nMo hinh {args.model} | {n_par:,} tham so | "
      f"~{n_par * 4 / 1024:.1f} KB o float32 | "
      f"~{n_par / 1024:.1f} KB o int8")
if args.fixed_thr is not None:
    print(f"Nguong quyet dinh: CO DINH = {args.fixed_thr}")
else:
    print(f"Nguong quyet dinh: chon tren validation, MIN_SENS = {MIN_SENS}")
print(f"Danh gia muc su kien: delta = {args.delta_s} s, "
      f"thoi gian tro = {args.refractory_s} s\n")
tmp.summary()
del tmp
tf.keras.backend.clear_session()

# ------------------------- Vong lap LOSO -------------------------
folds = list(loso_folds(subject, "SA"))
if args.folds:
    folds = folds[:args.folds]

rows = []
t0 = time.time()

for i, (held, tr, te) in enumerate(folds, 1):
    assert_no_leakage(subject, tr, te, trial_id, name=held)

    val_subs = pick_val_subjects(subject[tr],
                                 cfg["split"]["n_val_subjects"], args.seed)
    val = np.isin(subject, list(val_subs)) & tr
    fit = tr & ~val

    Xtr, (Xva, Xte), _ = normalize(X[fit], [X[val], X[te]])

    model = build((WIN, 3))
    model = compile_and_fit(model, Xtr, y[fit], Xva, y[val],
                            epochs=args.epochs, bs=args.bs, seed=args.seed)

    p_va = model.predict(Xva, verbose=0).ravel()
    thr = (float(args.fixed_thr) if args.fixed_thr is not None
           else pick_threshold(y[val], p_va, MIN_SENS))

    p_te = model.predict(Xte, verbose=0).ravel()
    pred = (p_te >= thr).astype(int)

    # luu du doan de ve duong cong Precision-Recall sau nay
    Path("results/preds").mkdir(parents=True, exist_ok=True)
    np.save(f"results/preds/{args.model.lower()}_{held}.npy",
            np.stack([y[te].astype(np.float32), p_te]))

    wm = window_metrics(y[te], pred)
    em_old = event_metrics(y[te], pred, trial_id[te])
    em = event_metrics_v2(y[te], pred, trial_id[te], win_start[te],
                          WIN, FS, args.delta_s, args.refractory_s)

    rows.append({
        "subject": held, "thr": thr,
        **{k: wm[k] for k in ["sensitivity", "specificity", "precision",
                              "f1", "mcc", "tp", "fp", "fn"]},
        "event_recall": em["event_recall"],
        "event_precision": em["event_precision"],
        "event_f1": em["event_f1"],
        "false_alarms": em["false_alarms"],
        "recorded_hours": em["recorded_hours"],
        "fa_per_hour": em["fa_per_hour"],
        "detected": em["detected"], "missed": em["missed"],
        "event_sens_old": em_old["event_sensitivity"],
        "missed_events_old": em_old["missed"],
    })
    print(f"[{i}/{len(folds)}] {held} | sens {wm['sensitivity']:.3f} "
          f"| ev_recall {em['event_recall']:.3f} "
          f"| ev_prec {em['event_precision']:.3f} "
          f"| FA/h {em['fa_per_hour']:.2f} | {time.time() - t0:.0f}s")

    tf.keras.backend.clear_session()

# ------------------------- Tong hop -------------------------
res = pd.DataFrame(rows)
print("\n" + "=" * 80)
print(f"KET QUA {args.model} QUA {len(res)} VONG LAP")
print("=" * 80)
print(res.round(3).to_string(index=False))

print("\n--- Chi so muc CUA SO ---")
for c in ["sensitivity", "specificity", "precision", "f1", "mcc"]:
    print(f"  {c:16s}: {res[c].mean():.4f}  (sd {res[c].std():.4f})")

print("\n--- Chi so muc SU KIEN, dinh nghia chat ---")
for c in ["event_recall", "event_precision", "event_f1", "fa_per_hour"]:
    print(f"  {c:16s}: {res[c].mean():.4f}  (sd {res[c].std():.4f})")
print(f"  {'tong su kien':16s}: "
      f"{int(res.detected.sum() + res.missed.sum()):,} "
      f"(phat hien {int(res.detected.sum()):,}, "
      f"bo sot {int(res.missed.sum()):,})")
print(f"  {'canh bao sai':16s}: {int(res.false_alarms.sum()):,} "
      f"tren {res.recorded_hours.sum():.1f} gio ghi hinh")

print("\n--- Doi chieu hai dinh nghia muc su kien ---")
print(f"  Dinh nghia long (cu) : {res.event_sens_old.mean():.4f}")
print(f"  Dinh nghia chat (moi): {res.event_recall.mean():.4f}")
print(f"  Chenh lech           : "
      f"{(res.event_sens_old.mean() - res.event_recall.mean())*100:+.2f} diem")

# ------------------------- Luu ket qua -------------------------
tag = f"{args.model.lower()}_bs{args.bs}_s{args.seed}"
if args.fixed_thr is not None:
    tag += f"_fixthr{args.fixed_thr}"
tag += "_evv2"

Path("results").mkdir(exist_ok=True)
res.to_csv(f"results/{tag}_loso.csv", index=False, encoding="utf-8-sig")

summary = {
    "model": args.model,
    "params": int(n_par),
    "size_fp32_kb": round(n_par * 4 / 1024, 1),
    "size_int8_kb_est": round(n_par / 1024, 1),
    "n_folds": len(res),
    "seed": args.seed,
    "batch_size": args.bs,
    "epochs": args.epochs,
    "threshold_mode": ("fixed" if args.fixed_thr is not None
                       else f"val_min_sens_{MIN_SENS}"),
    "fixed_thr": args.fixed_thr,
    "event_delta_s": args.delta_s,
    "event_refractory_s": args.refractory_s,
    "runtime_s": round(time.time() - t0),
    **{f"{c}_mean": float(res[c].mean()) for c in
       ["sensitivity", "specificity", "precision", "f1", "mcc",
        "event_recall", "event_precision", "event_f1", "fa_per_hour",
        "event_sens_old", "thr"]},
    **{f"{c}_std": float(res[c].std()) for c in
       ["sensitivity", "specificity", "precision", "f1",
        "event_recall", "event_precision"]},
    "total_events": int(res.detected.sum() + res.missed.sum()),
    "total_detected": int(res.detected.sum()),
    "total_missed": int(res.missed.sum()),
    "total_false_alarms": int(res.false_alarms.sum()),
    "total_recorded_hours": float(res.recorded_hours.sum()),
}
json.dump(summary, open(f"results/{tag}_summary.json", "w"), indent=2)

print(f"\nDa luu results/{tag}_loso.csv va _summary.json "
      f"({time.time() - t0:.0f}s)")