"""
Phan tang (tang loc DS-CNN nho + B1 INT8) voi nhieu hat giong huan luyen.

Giong het run_cascade_v2.py (ban "lan2"), chi khac:
  - cach chia tap kiem dinh CO DINH theo hat giong cau hinh (42), chi doi hat
    giong HUAN LUYEN -> moi khac biet giua cac lan chay chi do huan luyen
  - ghi ket qua sau MOI VONG (dung giua chung bang Ctrl+C roi chay lai lenh cu
    se lam tiep), khong luu duong cong H2 (da co o lan chay chinh)
Moi vong ghi ca phan tang o 6 muc tieu va "B1 chay lien tuc" dung chinh tang 2
cua vong do -> so sanh GHEP CAP trong cung lan huan luyen.

Hat giong 42 KHONG chay lai: lay tu results/cascade_v2_dscnn_nho_f23_s42_lan2.csv
va ..._lan2_b1lientuc.csv.

Chay (Anaconda Prompt, env fall, thu muc goc du an), ~75 phut moi hat giong:
    python run_hatgiong_phantang.py               # hat giong 1 2 3 (~4 gio)
    python run_hatgiong_phantang.py --seeds 1     # mot hat giong

Sinh ra:
    results/hatgiong_phantang.csv          phan tang, moi (hat giong, vong, muc tieu)
    results/hatgiong_phantang_b1.csv       B1 INT8 lien tuc cung lan, moi (hat giong, vong)
    results/hatgiong_phantang_tonghop.txt  bang tong hop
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
from optimize.quantize import convert_int8_full, tflite_predict

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--thr2", type=float, default=0.5)
args = ap.parse_args()
assert 42 not in args.seeds, "Hat giong 42 da co ket qua (lan2), khong chay lai"

TARGET_SENS = [0.9999, 0.999, 0.99, 0.98, 0.95, 0.90]
MAIN = 0.98                      # diem lam viec chinh cua khoa luan
DELTA_S, REFRAC_S = 1.0, 5.0
LAT_T1, LAT_B1 = 1801, 8537      # do tre do tren ESP32-S3 (us), dung uoc luong do tre TB

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS = cfg["sampling"]["target_hz"]
WIN = int(cfg["window"]["seconds"] * FS)
MARGIN = int(cfg["window"]["label_margin_s"] * FS)
VAL_SEED, NVAL = cfg["seed"], cfg["split"]["n_val_subjects"]
RES = Path("results")
OUT_C, OUT_B = RES / "hatgiong_phantang.csv", RES / "hatgiong_phantang_b1.csv"
REF_C = RES / "cascade_v2_dscnn_nho_f23_s42_lan2.csv"
REF_B = RES / "cascade_v2_dscnn_nho_f23_s42_lan2_b1lientuc.csv"

d = np.load(f"data/processed/sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz", allow_pickle=True)
X, y = d["X"], d["y"]
subject, trial_id, win_start = d["subject"], d["trial_id"], d["win_start"]
EVK = ["event_recall", "event_precision", "detected", "missed", "false_alarms",
       "recorded_hours", "fa_per_hour"]


def op_for_target_sens(scores_val, y_val, target):
    pos = scores_val[y_val == 1]
    return float(scores_val.min()) if len(pos) == 0 else float(np.quantile(pos, 1.0 - target))


def append(path, rows):
    pd.DataFrame(rows).to_csv(path, mode="a", index=False, header=not path.exists(),
                              encoding="utf-8-sig")


done = set(map(tuple, pd.read_csv(OUT_B)[["seed", "fold"]].values)) if OUT_B.exists() else set()
folds = list(loso_folds(subject, "SA"))
t0 = time.time()
for seed in args.seeds:
    t1 = time.time()
    for fi, (held, tr, te) in enumerate(folds, 1):
        if (seed, held) in done:
            continue
        assert_no_leakage(subject, tr, te, trial_id, name=held)
        val_subs = pick_val_subjects(subject[tr], NVAL, VAL_SEED)
        val = np.isin(subject, list(val_subs)) & tr
        fit = tr & ~val
        Xtr, (Xva, Xte), _ = normalize(X[fit], [X[val], X[te]])

        m1 = compile_and_fit(build_ds_cnn((WIN, 3), n_filters=(8, 16, 16)), Xtr, y[fit],
                             Xva, y[val], epochs=args.epochs, bs=args.bs, seed=seed)
        q1 = convert_int8_full(m1, Xtr, y[fit], seed=seed)
        s_va, s_te = tflite_predict(q1, Xva), tflite_predict(q1, Xte)
        tf.keras.backend.clear_session()

        m2 = compile_and_fit(build_cnn1d((WIN, 3)), Xtr, y[fit], Xva, y[val],
                             epochs=args.epochs, bs=args.bs, seed=seed)
        q2 = convert_int8_full(m2, Xtr, y[fit], seed=seed)
        p2_te = tflite_predict(q2, Xte)
        tf.keras.backend.clear_session()

        yte, tid, wst = y[te], trial_id[te], win_start[te]
        crow = []
        for tgt in TARGET_SENS:
            op = op_for_target_sens(s_va, y[val], tgt)
            fired = s_te >= op
            pred = np.zeros(len(yte), dtype=int)
            pred[fired] = (p2_te[fired] >= args.thr2).astype(int)
            wm = window_metrics(yte, pred)
            em = event_metrics_v2(yte, pred, tid, wst, WIN, FS, DELTA_S, REFRAC_S)
            crow.append({"seed": seed, "fold": held, "target_sens_val": tgt, "op": op,
                         "activation_rate": float(fired.mean()),
                         "tier1_sens_test": float(fired[yte == 1].mean()),
                         "win_sens": wm["sensitivity"], "win_prec": wm["precision"],
                         **{k: em[k] for k in EVK}})
        pred_b1 = (p2_te >= args.thr2).astype(int)
        wm = window_metrics(yte, pred_b1)
        em = event_metrics_v2(yte, pred_b1, tid, wst, WIN, FS, DELTA_S, REFRAC_S)
        append(OUT_C, crow)          # ghi phan tang truoc, B1 sau: B1 la dau hieu "vong da xong"
        append(OUT_B, [{"seed": seed, "fold": held, "win_sens": wm["sensitivity"],
                        "win_prec": wm["precision"], **{k: em[k] for k in EVK}}])
        c98 = [r for r in crow if r["target_sens_val"] == MAIN][0]
        print(f"[hat giong {seed}] [{fi}/23] {held} | phan tang bo sot {c98['missed']} "
              f"/ B1 bo sot {em['missed']} | kich hoat {c98['activation_rate']*100:.1f}% "
              f"| {time.time()-t1:.0f}s")

# =================== TONG HOP (gom ca hat giong 42 / lan2) ===================
L = []
def out(s=""):
    print(s); L.append(s)

C = pd.read_csv(OUT_C) if OUT_C.exists() else pd.DataFrame()
B = pd.read_csv(OUT_B) if OUT_B.exists() else pd.DataFrame()
if REF_C.exists() and REF_B.exists():
    C = pd.concat([pd.read_csv(REF_C).assign(seed=42), C])
    B = pd.concat([pd.read_csv(REF_B).assign(seed=42), B])
# tranh trung lap neu mot vong bi ghi phan tang nhung chua kip ghi B1
C = C.merge(B[["seed", "fold"]], on=["seed", "fold"])

out("=" * 100)
out("PHAN TANG VOI NHIEU HAT GIONG — so voi B1 INT8 chay lien tuc CUNG lan huan luyen")
out("=" * 100)
nf = B.groupby("seed").fold.count()
c98 = C[np.isclose(C.target_sens_val, MAIN)].groupby("seed").agg(
    kich_hoat=("activation_rate", "mean"), do_nhay=("event_recall", "mean"),
    bo_sot=("missed", "sum"), canh_bao_sai=("false_alarms", "sum"),
    fa_gio=("fa_per_hour", "mean"))
b1 = B.groupby("seed").agg(do_nhay=("event_recall", "mean"), bo_sot=("missed", "sum"),
                           canh_bao_sai=("false_alarms", "sum"), fa_gio=("fa_per_hour", "mean"))
t = pd.DataFrame({"so_vong": nf,
                  "kich_hoat_%": c98.kich_hoat * 100,
                  "do_tre_uoc_us": LAT_T1 + c98.kich_hoat * LAT_B1,
                  "PT_do_nhay": c98.do_nhay, "B1_do_nhay": b1.do_nhay,
                  "PT_bo_sot": c98.bo_sot, "B1_bo_sot": b1.bo_sot,
                  "bo_sot_them": c98.bo_sot - b1.bo_sot,
                  "PT_canh_bao_sai": c98.canh_bao_sai, "B1_canh_bao_sai": b1.canh_bao_sai,
                  "PT_fa_gio": c98.fa_gio, "B1_fa_gio": b1.fa_gio})
out(f"\nDiem lam viec chinh (muc tieu do nhay tang loc tren kiem dinh = {MAIN})")
out(t.round(4).to_string())
full = t[t.so_vong == 23]
if len(full):
    out(f"\n  Tren {len(full)} hat giong du 23 vong:")
    out(f"    bo sot them so voi B1: {full.bo_sot_them.astype(int).tolist()} "
        f"(TB {full.bo_sot_them.mean():.2f}) -> phan tang bo sot nhieu hon o "
        f"{int((full.bo_sot_them > 0).sum())}/{len(full)} hat giong, bang o "
        f"{int((full.bo_sot_them == 0).sum())}, it hon o {int((full.bo_sot_them < 0).sum())}")
    out(f"    giam do nhay: TB {(full.B1_do_nhay - full.PT_do_nhay).mean()*100:.2f} diem "
        f"(min {(full.B1_do_nhay - full.PT_do_nhay).min()*100:.2f}, "
        f"max {(full.B1_do_nhay - full.PT_do_nhay).max()*100:.2f})")
    out(f"    canh bao sai: phan tang {full.PT_canh_bao_sai.astype(int).tolist()} "
        f"so voi B1 {full.B1_canh_bao_sai.astype(int).tolist()}")
    out(f"    kich hoat TB {full['kich_hoat_%'].mean():.2f} % -> do tre uoc luong TB "
        f"{full.do_tre_uoc_us.mean():.0f} us (giam {LAT_B1 / full.do_tre_uoc_us.mean():.2f} lan "
        f"so voi B1 lien tuc {LAT_B1} us)")

out("\nTat ca muc tieu (trung binh qua cac hat giong du 23 vong):")
ok = full.index if len(full) else []
g = C[C.seed.isin(ok)].groupby(["target_sens_val", "seed"]).agg(
    kich_hoat=("activation_rate", "mean"), do_nhay=("event_recall", "mean"),
    bo_sot=("missed", "sum"), fa_gio=("fa_per_hour", "mean")).groupby("target_sens_val").agg(
    ["mean", "min", "max"])
out(g.round(4).to_string())

p10 = RES / "hatgiong_loso.csv"
if p10.exists() and (RES / "tanso_b1_10hz_loso.csv").exists():
    h = pd.concat([pd.read_csv(RES / "tanso_b1_10hz_loso.csv").assign(seed=42), pd.read_csv(p10)])
    h = h.groupby("seed").agg(bo_sot=("missed", "sum"), canh_bao_sai=("false_alarms", "sum"))
    out(f"\n  Doi chieu B1 o 10 Hz (dau phay dong, 4 hat giong): bo sot {h.bo_sot.tolist()}, "
        f"canh bao sai {h.canh_bao_sai.tolist()}, do tre 3.177 us")
(RES / "hatgiong_phantang_tonghop.txt").write_text("\n".join(L), encoding="utf-8")
print(f"\nDa luu results/hatgiong_phantang*.csv, hatgiong_phantang_tonghop.txt "
      f"({(time.time()-t0)/60:.0f} phut)")
