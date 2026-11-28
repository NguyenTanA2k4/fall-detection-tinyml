"""
B1 o 10 Hz: danh gia LOSO ca ban dau phay dong (FP32) VA ban INT8 cua CUNG mo hinh.

Muc dich: so sanh B1 o 10 Hz voi phan tang (INT8) trong cung dieu kien luong tu hoa.
Moi vong: huan luyen B1 (cua so 20 mau), du doan bang FP32, luong tu hoa INT8 toan
phan (giong export / run_cascade_v2), du doan lai bang INT8 -> hai ket qua GHEP CAP
cua cung mot mo hinh. Cach chia du lieu giu nguyen (kiem dinh chon bang hat giong 42).

Chay (Anaconda Prompt, env fall, thu muc goc du an), ~30 phut moi hat giong:
    python run_int8_10hz.py                 # hat giong 42 1 2 3 (~2 gio)
    python run_int8_10hz.py --seeds 42      # chi mot hat giong (~30 phut)
Dung giua chung (Ctrl+C) roi chay lai lenh cu se lam tiep.

Sinh ra:
    results/int8_10hz_loso.csv        moi (hat giong, vong, ban FP32/INT8)
    results/int8_10hz_tonghop.txt     bang tong hop + so voi phan tang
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
from train_utils import normalize, compile_and_fit
from metrics import window_metrics, event_metrics_v2
from optimize.quantize import convert_int8_full, tflite_predict

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2, 3])
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--bs", type=int, default=256)
args = ap.parse_args()

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS = 10
WIN, MARGIN = int(cfg["window"]["seconds"] * FS), int(cfg["window"]["label_margin_s"] * FS)
VAL_SEED, NVAL = cfg["seed"], cfg["split"]["n_val_subjects"]
DELTA_S, REFRAC_S = 1.0, 5.0
RES = Path("results")
OUT = RES / "int8_10hz_loso.csv"
EVK = ["event_recall", "event_precision", "detected", "missed", "false_alarms",
       "recorded_hours", "fa_per_hour"]

d = np.load(Path(cfg["data"]["out_dir"]) / f"sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz",
            allow_pickle=True)
X, y = d["X"], d["y"]
subject, tid, wst = d["subject"].astype(str), d["trial_id"].astype(str), d["win_start"]

done = set(map(tuple, pd.read_csv(OUT)[["seed", "subject"]].values)) if OUT.exists() else set()
folds = list(loso_folds(subject, "SA"))
t0 = time.time()
for seed in args.seeds:
    t1 = time.time()
    for i, (held, tr, te) in enumerate(folds, 1):
        if (seed, held) in done:
            continue
        assert_no_leakage(subject, tr, te, tid, name=held)
        val_subs = pick_val_subjects(subject[tr], NVAL, VAL_SEED)
        val = np.isin(subject, list(val_subs)) & tr
        fit = tr & ~val
        Xtr, (Xva, Xte), _ = normalize(X[fit], [X[val], X[te]])
        m = compile_and_fit(build_cnn1d((WIN, 3)), Xtr, y[fit], Xva, y[val],
                            epochs=args.epochs, bs=args.bs, seed=seed)
        p_fp = m.predict(Xte, verbose=0).ravel()
        p_q = tflite_predict(convert_int8_full(m, Xtr, y[fit], seed=seed), Xte)
        rows = []
        for ban, p in [("FP32", p_fp), ("INT8", p_q)]:
            pred = (p >= 0.5).astype(int)
            wm = window_metrics(y[te], pred)
            em = event_metrics_v2(y[te], pred, tid[te], wst[te], WIN, FS, DELTA_S, REFRAC_S)
            rows.append({"seed": seed, "subject": held, "ban": ban,
                         "sensitivity": wm["sensitivity"], "precision": wm["precision"],
                         **{k: em[k] for k in EVK}})
        pd.DataFrame(rows).to_csv(OUT, mode="a", index=False, header=not OUT.exists(),
                                  encoding="utf-8-sig")
        print(f"[hat giong {seed}] [{i}/23] {held} | bo sot FP32 {rows[0]['missed']} "
              f"/ INT8 {rows[1]['missed']} | canh bao sai FP32 {rows[0]['false_alarms']} "
              f"/ INT8 {rows[1]['false_alarms']} | {time.time()-t1:.0f}s")
        tf.keras.backend.clear_session()

# ============================ TONG HOP ============================
L = []
def out(s=""):
    print(s); L.append(s)

r = pd.read_csv(OUT)
g = r.groupby(["seed", "ban"]).agg(so_vong=("subject", "count"),
                                   do_nhay_su_kien=("event_recall", "mean"),
                                   bo_sot=("missed", "sum"), canh_bao_sai=("false_alarms", "sum"),
                                   fa_moi_gio=("fa_per_hour", "mean"),
                                   precision_cua_so=("precision", "mean")).reset_index()
out("=" * 92)
out("B1 o 10 Hz — FP32 va INT8 cua CUNG mo hinh, LOSO 23 vong nhom SA, nguong 0,5")
out("=" * 92)
out(g.round(4).to_string(index=False))
full = g[g.so_vong == 23]
tb = full.groupby("ban")[["do_nhay_su_kien", "bo_sot", "canh_bao_sai", "fa_moi_gio"]].mean()
out("\nTrung binh cac hat giong du 23 vong:")
out(tb.round(4).to_string())
w = full.pivot(index="seed", columns="ban", values="bo_sot")
if {"FP32", "INT8"} <= set(w.columns):
    dd = (w.INT8 - w.FP32).dropna()
    out(f"\n  INT8 - FP32 (bo sot) theo hat giong: {dd.astype(int).to_dict()}")

PT_C, PT_B = RES / "hatgiong_phantang.csv", RES / "cascade_v2_dscnn_nho_f23_s42_lan2.csv"
if PT_C.exists() and PT_B.exists():
    C = pd.concat([pd.read_csv(PT_B).assign(seed=42), pd.read_csv(PT_C)])
    C = C[np.isclose(C.target_sens_val, 0.98)].rename(columns={"fold": "subject"})
    pc = C.groupby("seed").agg(bo_sot=("missed", "sum"), canh_bao_sai=("false_alarms", "sum"),
                               do_nhay=("event_recall", "mean"))
    q = full[full.ban == "INT8"].set_index("seed")
    ok = [s for s in q.index if s in pc.index]
    if ok:
        out("\nSo voi phan tang 50 Hz (INT8, muc 0,98), cung hat giong:")
        for s in ok:
            out(f"  hat giong {s:>2}: bo sot B1 10 Hz INT8 {int(q.bo_sot[s]):2d} vs phan tang "
                f"{int(pc.bo_sot[s]):2d} | canh bao sai {int(q.canh_bao_sai[s]):2d} vs "
                f"{int(pc.canh_bao_sai[s]):2d}")
        out(f"  Trung binh: bo sot {q.loc[ok].bo_sot.mean():.2f} vs {pc.loc[ok].bo_sot.mean():.2f} "
            f"| canh bao sai {q.loc[ok].canh_bao_sai.mean():.2f} vs {pc.loc[ok].canh_bao_sai.mean():.2f} "
            f"| do nhay {q.loc[ok].do_nhay_su_kien.mean():.4f} vs {pc.loc[ok].do_nhay.mean():.4f}")
(RES / "int8_10hz_tonghop.txt").write_text("\n".join(L), encoding="utf-8")
print(f"\nDa luu {OUT}, results/int8_10hz_tonghop.txt ({(time.time()-t0)/60:.0f} phut)")
