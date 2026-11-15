"""
Luong tu hoa B1 va B2 sang INT8, do dung luong that va do suy giam chat luong.
Chay LOSO rut gon de tiet kiem thoi gian, mac dinh 5 vong.

Vi du:
    python run_quantize.py --model B2 --folds 5
    python run_quantize.py --model B1 --folds 5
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
from metrics import window_metrics, event_metrics
from optimize.quantize import (convert_fp32, convert_dynamic,
                               convert_int8_full, tflite_predict,
                               arena_size_bytes)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="B2", choices=["B1", "B2"])
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--thr", type=float, default=0.5)
args = ap.parse_args()

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS = cfg["sampling"]["target_hz"]
WIN = int(cfg["window"]["seconds"] * FS)
MARGIN = int(cfg["window"]["label_margin_s"] * FS)

d = np.load(f"data/processed/sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz",
            allow_pickle=True)
X, y = d["X"], d["y"]
subject, trial_id = d["subject"], d["trial_id"]

build = build_cnn1d if args.model == "B1" else build_ds_cnn
Path("models_out").mkdir(exist_ok=True)

VARIANTS = ["fp32_keras", "fp32_tflite", "dynamic_int8", "full_int8"]
rows, t0 = [], time.time()

folds = list(loso_folds(subject, "SA"))[:args.folds]

for i, (held, tr, te) in enumerate(folds, 1):
    assert_no_leakage(subject, tr, te, trial_id, name=held)
    val_subs = pick_val_subjects(subject[tr], cfg["split"]["n_val_subjects"],
                                 args.seed)
    val = np.isin(subject, list(val_subs)) & tr
    fit = tr & ~val

    Xtr, (Xva, Xte), _ = normalize(X[fit], [X[val], X[te]])

    model = build((WIN, 3))
    model = compile_and_fit(model, Xtr, y[fit], Xva, y[val],
                            epochs=args.epochs, bs=args.bs, seed=args.seed)
    n_par = model.count_params()

    blobs = {
        "fp32_tflite": convert_fp32(model),
        "dynamic_int8": convert_dynamic(model),
        "full_int8": convert_int8_full(model, Xtr, y[fit], seed=args.seed),
    }

    for name in VARIANTS:
        if name == "fp32_keras":
            p = model.predict(Xte, verbose=0).ravel()
            size_kb = n_par * 4 / 1024      # trong so thuan, KHONG phai kich thuoc tep
            arena_kb = np.nan
        else:
            b = blobs[name]
            p = tflite_predict(b, Xte)
            size_kb = len(b) / 1024
            arena_kb = arena_size_bytes(b) / 1024
            if i == 1:
                (Path("models_out") /
                 f"{args.model}_{name}.tflite").write_bytes(b)

        pred = (p >= args.thr).astype(int)
        wm = window_metrics(y[te], pred)
        em = event_metrics(y[te], pred, trial_id[te])
        rows.append({
            "fold": held, "variant": name,
            "size_kb": round(size_kb, 2),
            "arena_kb": round(arena_kb, 2) if arena_kb == arena_kb else None,
            **{k: wm[k] for k in ["sensitivity", "specificity", "precision",
                                  "f1", "mcc", "fp", "fn"]},
            "event_sens": em["event_sensitivity"],
        })

    print(f"[{i}/{len(folds)}] {held} xong | {time.time() - t0:.0f}s")
    tf.keras.backend.clear_session()

res = pd.DataFrame(rows)

print("\n" + "=" * 82)
print(f"KET QUA LUONG TU HOA — {args.model}, {len(folds)} vong LOSO, "
      f"{n_par:,} tham so")
print("=" * 82)
agg = (res.groupby("variant")
          .agg(size_kb=("size_kb", "mean"),
               arena_kb=("arena_kb", "mean"),
               sens=("sensitivity", "mean"),
               sens_sd=("sensitivity", "std"),
               spec=("specificity", "mean"),
               prec=("precision", "mean"),
               f1=("f1", "mean"),
               event_sens=("event_sens", "mean"))
          .reindex(VARIANTS).round(4))
print(agg.to_string())

# ---------------- So sanh voi moc dung: fp32_tflite ----------------
base = agg.loc["fp32_tflite"]
print("\n" + "-" * 82)
print("SO VOI FP32 TFLITE (moc so sanh dung, cung dinh dang tep)")
print("-" * 82)
for v in ["dynamic_int8", "full_int8"]:
    r = agg.loc[v]
    print(f"  {v:14s}: sens {r.sens - base.sens:+.4f} | "
          f"f1 {r.f1 - base.f1:+.4f} | "
          f"tep {r.size_kb / base.size_kb * 100:5.1f}% | "
          f"arena {r.arena_kb / base.arena_kb * 100:5.1f}%")

# ---------------- Phan tich chi phi dinh dang ----------------
w_fp32 = n_par * 4 / 1024
w_int8 = n_par * 1 / 1024
oh_fp32 = base.size_kb - w_fp32
oh_int8 = agg.loc["full_int8"].size_kb - w_int8

print("\n" + "-" * 82)
print("PHAN TICH CHI PHI DINH DANG TEP")
print("-" * 82)
print(f"  Trong so thuan FP32        : {w_fp32:7.2f} KB")
print(f"  Trong so thuan INT8        : {w_int8:7.2f} KB  "
      f"(giam {w_fp32 / w_int8:.1f} lan)")
print(f"  Kich thuoc tep FP32 tflite : {base.size_kb:7.2f} KB  "
      f"-> chi phi dinh dang {oh_fp32:.2f} KB")
print(f"  Kich thuoc tep INT8 tflite : {agg.loc['full_int8'].size_kb:7.2f} KB  "
      f"-> chi phi dinh dang {oh_int8:.2f} KB")
print(f"\n  Ti le trong so trong tep FP32: "
      f"{w_fp32 / base.size_kb * 100:.1f}%")
print(f"  Ti le trong so trong tep INT8: "
      f"{w_int8 / agg.loc['full_int8'].size_kb * 100:.1f}%")
print("\n  Luu y: mo hinh cang nho thi chi phi dinh dang cang lan at trong so,")
print("  nen luong tu hoa cang it giam duoc kich thuoc TEP. Loi ich chinh")
print("  cua luong tu hoa toan phan nam o VUNG NHO TENSOR, khong phai o tep.")

print("\n" + "-" * 82)
print("GHI CHU")
print("-" * 82)
print(f"  Dong 'fp32_keras' ({agg.loc['fp32_keras'].size_kb:.2f} KB) la dung "
      f"luong trong so thuan,")
print("  KHONG phai kich thuoc tep. Khong dung dong nay lam moc so sanh dung luong.")
print("  Con so arena la uoc luong tho (tong moi tensor). TFLite Micro tai su dung")
print("  bo dem nen arena that se nho hon. So chinh thuc phai lay tu")
print("  interpreter->arena_used_bytes() do tren thiet bi.")

Path("results").mkdir(exist_ok=True)
tag = f"quant_{args.model.lower()}_f{args.folds}_s{args.seed}"
res.to_csv(f"results/{tag}.csv", index=False, encoding="utf-8-sig")
agg.to_csv(f"results/{tag}_agg.csv", encoding="utf-8-sig")
print(f"\nDa luu results/{tag}.csv, results/{tag}_agg.csv va "
      f"models_out/*.tflite ({time.time() - t0:.0f}s)")