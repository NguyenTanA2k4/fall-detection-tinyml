"""
Kiem chung gia thuyet H3: tia khong cau truc khong giam duoc
vung nho tensor tren vi dieu khien, chi tia co cau truc moi giam that.
"""
import sys, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.splits import loso_folds, pick_val_subjects, assert_no_leakage
from models.cnn import build_cnn1d
from train_utils import normalize, compile_and_fit, class_weights
from metrics import window_metrics, event_metrics
from optimize.quantize import convert_int8_full, tflite_predict, arena_size_bytes
from optimize.prune import (prune_unstructured, strip_pruning, measure_sparsity,
                            prune_structured_cnn1d)

import tensorflow_model_optimization as tfmot

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, default=3)
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--ft_epochs", type=int, default=20, help="epoch tinh chinh sau tia")
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--ratio", type=float, default=0.5, help="ti le tia")
args = ap.parse_args()

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS = cfg["sampling"]["target_hz"]
WIN = int(cfg["window"]["seconds"] * FS)
MARGIN = int(cfg["window"]["label_margin_s"] * FS)

d = np.load(f"data/processed/sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz",
            allow_pickle=True)
X, y = d["X"], d["y"]
subject, trial_id = d["subject"], d["trial_id"]

rows, t0 = [], time.time()
folds = list(loso_folds(subject, "SA"))[:args.folds]

for i, (held, tr, te) in enumerate(folds, 1):
    assert_no_leakage(subject, tr, te, trial_id, name=held)
    val_subs = pick_val_subjects(subject[tr], cfg["split"]["n_val_subjects"],
                                 args.seed)
    val = np.isin(subject, list(val_subs)) & tr
    fit = tr & ~val
    Xtr, (Xva, Xte), _ = normalize(X[fit], [X[val], X[te]])

    def evaluate(model, name, extra=None):
        blob = convert_int8_full(model, Xtr, y[fit], seed=args.seed)
        p = tflite_predict(blob, Xte)
        pred = (p >= args.thr).astype(int)
        wm = window_metrics(y[te], pred)
        em = event_metrics(y[te], pred, trial_id[te])
        rows.append({"fold": held, "variant": name,
                     "params": int(model.count_params()),
                     "size_kb": round(len(blob) / 1024, 2),
                     "arena_kb": round(arena_size_bytes(blob) / 1024, 2),
                     **{k: wm[k] for k in ["sensitivity", "specificity",
                                           "precision", "f1", "fp", "fn"]},
                     "event_sens": em["event_sensitivity"],
                     **(extra or {})})

    # ---------- 1. Goc ----------
    base = build_cnn1d((WIN, 3))
    base = compile_and_fit(base, Xtr, y[fit], Xva, y[val],
                           epochs=args.epochs, bs=args.bs, seed=args.seed)
    evaluate(base, "goc", {"sparsity": round(measure_sparsity(base), 3)})

    # ---------- 2. Tia khong cau truc ----------
    steps = int(np.ceil(fit.sum() / args.bs)) * args.ft_epochs
    clone = tf.keras.models.clone_model(base)
    clone.set_weights(base.get_weights())      # sao chep TRUOC khi boc
    pm = prune_unstructured(clone, args.ratio, 0, steps)
    pm.compile(optimizer=tf.keras.optimizers.Adam(5e-4),
               loss="binary_crossentropy",
               metrics=[tf.keras.metrics.AUC(curve="PR", name="auprc")])
    pm.fit(Xtr, y[fit], validation_data=(Xva, y[val]),
           epochs=args.ft_epochs, batch_size=args.bs,
           class_weight=class_weights(y[fit]),
           callbacks=[tfmot.sparsity.keras.UpdatePruningStep()], verbose=0)
    pm = strip_pruning(pm)
    evaluate(pm, "tia_khong_cau_truc",
             {"sparsity": round(measure_sparsity(pm), 3)})

    # ---------- 3. Tia co cau truc ----------
    sm, new_filters = prune_structured_cnn1d(base, (WIN, 3), args.ratio)
    sm = compile_and_fit(sm, Xtr, y[fit], Xva, y[val],
                         epochs=args.ft_epochs, bs=args.bs, lr=5e-4,
                         seed=args.seed)
    evaluate(sm, "tia_co_cau_truc",
             {"sparsity": round(measure_sparsity(sm), 3),
              "filters": str(new_filters)})

    print(f"[{i}/{len(folds)}] {held} xong | {time.time()-t0:.0f}s")
    tf.keras.backend.clear_session()

res = pd.DataFrame(rows)
ORDER = ["goc", "tia_khong_cau_truc", "tia_co_cau_truc"]

print("\n" + "=" * 88)
print(f"KIEM CHUNG H3 — ti le tia {args.ratio}, {len(folds)} vong LOSO")
print("=" * 88)
agg = (res.groupby("variant")
          .agg(params=("params", "mean"), sparsity=("sparsity", "mean"),
               size_kb=("size_kb", "mean"), arena_kb=("arena_kb", "mean"),
               sens=("sensitivity", "mean"), spec=("specificity", "mean"),
               prec=("precision", "mean"), f1=("f1", "mean"),
               event_sens=("event_sens", "mean"))
          .reindex(ORDER).round(4))
print(agg.to_string())

b = agg.loc["goc"]
print("\n" + "-" * 88)
print("SO VOI MO HINH GOC (deu da luong tu hoa INT8 toan phan)")
print("-" * 88)
for v in ORDER[1:]:
    r = agg.loc[v]
    print(f"  {v:20s}: tham so {r.params/b.params*100:5.1f}% | "
          f"tep {r.size_kb/b.size_kb*100:5.1f}% | "
          f"arena {r.arena_kb/b.arena_kb*100:5.1f}% | "
          f"sens {r.sens-b.sens:+.4f} | f1 {r.f1-b.f1:+.4f}")

print("\n" + "-" * 88)
print("KET LUAN VE H3")
print("-" * 88)
u, st = agg.loc["tia_khong_cau_truc"], agg.loc["tia_co_cau_truc"]
print(f"  Tia khong cau truc: dua {u.sparsity*100:.0f}% trong so ve 0,")
print(f"    nhung so tham so van la {u.params:.0f} (khong doi),")
print(f"    arena {u.arena_kb:.1f} KB so voi goc {b.arena_kb:.1f} KB.")
print(f"  Tia co cau truc  : so tham so giam con {st.params:.0f},")
print(f"    arena {st.arena_kb:.1f} KB.")

Path("results").mkdir(exist_ok=True)
tag = f"prune_r{args.ratio}_f{args.folds}_s{args.seed}"
res.to_csv(f"results/{tag}.csv", index=False, encoding="utf-8-sig")
agg.to_csv(f"results/{tag}_agg.csv", encoding="utf-8-sig")
print(f"\nDa luu results/{tag}.csv ({time.time()-t0:.0f}s)")