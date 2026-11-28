"""
Lap lai voi nhieu hat giong ngau nhien: kiem tra ket qua 10 Hz co on dinh khong.

Chi doi HAT GIONG HUAN LUYEN (khoi tao trong so, xao tron du lieu, luong tu hoa).
Cach chia du lieu GIU NGUYEN nhu ket qua chinh: 3 doi tuong kiem dinh chon bang
hat giong cau hinh (42), nen moi khac biet giua cac lan chay chi do huan luyen.

Hai phan (chay ca hai theo mac dinh, phan (A) chay truoc vi nhanh):
  (A) caotuoi : B1, B2 o 10 Hz va 50 Hz. Moi hat giong huan luyen mot mo hinh
                trien khai tren toan nhom SA, luong tu hoa INT8, danh gia tren
                nhom cao tuoi y nhu run_caotuoi_tanso.py (SE06 + ADL cua 15 SE).
                ~5-10 phut moi hat giong.
  (B) loso    : B1 o 10 Hz (mac dinh) hoac 50 Hz (--loso_fs 50), LOSO 23 vong
                tren nhom SA, mo hinh dau phay dong, nguong 0,5 (y nhu
                run_tanso.py / run_baseline_b1.py). ~25-30 phut moi hat giong
                o 10 Hz, ~60 phut o 50 Hz.

Hat giong 42 KHONG chay lai: lay tu ket qua da co
  (A) results/caotuoi_tanso.csv
  (B) results/tanso_b1_10hz_loso.csv (10 Hz), results/b1_bs256_s42_fixthr0.5_evv2_loso.csv (50 Hz)

Chay (Anaconda Prompt, env fall, thu muc goc du an):
    python run_hatgiong.py                      # hat giong 1 2 3, ca (A) va (B)
    python run_hatgiong.py --phan caotuoi       # chi phan nhanh
    python run_hatgiong.py --seeds 1 2 3 4 5    # them hat giong
    python run_hatgiong.py --phan loso --loso_fs 50   # B1 o 50 Hz, ~3 gio
Dung giua chung (Ctrl+C) roi chay lai lenh cu se BO QUA phan da xong.

Sinh ra:
    results/hatgiong_caotuoi.csv, results/hatgiong_loso.csv (10 Hz),
    results/hatgiong_loso_50hz.csv (50 Hz)
    results/hatgiong_tonghop.txt   (bang tong hop, in ra man hinh)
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
from train_utils import normalize, compile_and_fit
from metrics import window_metrics, event_metrics_v2
from optimize.quantize import convert_int8_full, tflite_predict

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
ap.add_argument("--phan", nargs="+", default=["caotuoi", "loso"], choices=["caotuoi", "loso"])
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--loso_fs", type=int, default=10, choices=[10, 50])
args = ap.parse_args()
assert 42 not in args.seeds, "Hat giong 42 da co ket qua, khong chay lai"

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
WIN_S, MARGIN_S = cfg["window"]["seconds"], cfg["window"]["label_margin_s"]
VAL_SEED = cfg["seed"]                       # 42: giu nguyen cach chia
NVAL = cfg["split"]["n_val_subjects"]
DATA, RES = Path(cfg["data"]["out_dir"]), Path("results")
DELTA_S, REFRAC_S = 1.0, 5.0
BUILD = {"B1": build_cnn1d, "B2": build_ds_cnn}
OUT_CT = RES / "hatgiong_caotuoi.csv"
OUT_LOSO = {10: RES / "hatgiong_loso.csv", 50: RES / "hatgiong_loso_50hz.csv"}
REF42 = {10: RES / "tanso_b1_10hz_loso.csv", 50: RES / "b1_bs256_s42_fixthr0.5_evv2_loso.csv"}
OUT_LO = OUT_LOSO[args.loso_fs]
t0 = time.time()


def load(fs):
    win, margin = int(WIN_S * fs), int(MARGIN_S * fs)
    d = np.load(DATA / f"sisfall_{fs}hz_w{win}_m{margin}.npz", allow_pickle=True)
    tid = d["trial_id"].astype(str)
    act = (d["activity"].astype(str) if "activity" in d.files
           else np.array([t.split("_")[0] for t in tid]))
    return win, d["X"], d["y"], d["subject"].astype(str), tid, d["win_start"], act


def append(path, row):
    pd.DataFrame([row]).to_csv(path, mode="a", index=False, header=not path.exists(),
                               encoding="utf-8-sig")


# =====================================================================
# (A) NHOM CAO TUOI
# =====================================================================
if "caotuoi" in args.phan:
    done = (set(map(tuple, pd.read_csv(OUT_CT)[["seed", "mo_hinh", "tan_so_hz"]].values))
            if OUT_CT.exists() else set())
    for fs in [10, 50]:
        win, X, y, subject, tid, wst, act = load(fs)
        sa = np.char.startswith(subject, "SA")
        val_subs = pick_val_subjects(subject[sa], NVAL, VAL_SEED)
        val = np.isin(subject, list(val_subs)) & sa
        fit = sa & ~val
        se = np.char.startswith(subject, "SE")
        assert not (se & (fit | val)).any(), "LOI: doi tuong SE nam trong tap huan luyen"
        Xtr, (Xva, Xse), _ = normalize(X[fit], [X[val], X[se]])
        ys, ss, ts, ws = y[se], subject[se], tid[se], wst[se]
        m06, madl = ss == "SE06", np.char.startswith(act[se], "D")

        def ev(mask, pred):
            return event_metrics_v2(ys[mask], pred[mask], ts[mask], ws[mask],
                                    win, fs, DELTA_S, REFRAC_S)

        for seed in args.seeds:
            for mn in ["B1", "B2"]:
                if (seed, mn, fs) in done:
                    continue
                t1 = time.time()
                m = compile_and_fit(BUILD[mn]((win, 3)), Xtr, y[fit], Xva, y[val],
                                    epochs=args.epochs, bs=args.bs, seed=seed)
                blob = convert_int8_full(m, Xtr, y[fit], seed=seed)
                pred = (tflite_predict(blob, Xse) >= 0.5).astype(int)
                e06, eadl = ev(m06, pred), ev(madl, pred)
                append(OUT_CT, {"seed": seed, "mo_hinh": mn, "tan_so_hz": fs,
                                "SE06_phat_hien": e06["detected"], "SE06_bo_sot": e06["missed"],
                                "SE06_canh_bao_sai": e06["false_alarms"],
                                "ADL_canh_bao_sai": eadl["false_alarms"],
                                "ADL_gio": eadl["recorded_hours"],
                                "ADL_canh_bao_sai_moi_gio": eadl["fa_per_hour"]})
                print(f"[cao tuoi] hat giong {seed} | {mn} {fs} Hz | SE06 {e06['detected']}/75 "
                      f"| ADL {eadl['false_alarms']} canh bao sai ({time.time()-t1:.0f}s)")
                tf.keras.backend.clear_session()

# =====================================================================
# (B) LOSO NHOM SA — B1 o 10 Hz hoac 50 Hz
# =====================================================================
if "loso" in args.phan:
    fs = args.loso_fs
    win, X, y, subject, tid, wst, act = load(fs)
    done = (set(map(tuple, pd.read_csv(OUT_LO)[["seed", "subject"]].values))
            if OUT_LO.exists() else set())
    folds = list(loso_folds(subject, "SA"))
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
            m = compile_and_fit(build_cnn1d((win, 3)), Xtr, y[fit], Xva, y[val],
                                epochs=args.epochs, bs=args.bs, seed=seed)
            pred = (m.predict(Xte, verbose=0).ravel() >= 0.5).astype(int)
            wm = window_metrics(y[te], pred)
            em = event_metrics_v2(y[te], pred, tid[te], wst[te], win, fs, DELTA_S, REFRAC_S)
            append(OUT_LO, {"seed": seed, "subject": held,
                            "sensitivity": wm["sensitivity"], "precision": wm["precision"],
                            **{k: em[k] for k in ["event_recall", "event_precision", "detected",
                                                  "missed", "false_alarms", "recorded_hours",
                                                  "fa_per_hour"]}})
            print(f"[LOSO {fs} Hz] hat giong {seed} [{i}/23] {held} | ev_recall {em['event_recall']:.3f} "
                  f"| FA {em['false_alarms']} | {time.time()-t1:.0f}s")
            tf.keras.backend.clear_session()

# =====================================================================
# TONG HOP (gom ca hat giong 42 da co)
# =====================================================================
L = []
def out(s=""):
    print(s); L.append(s)

out("=" * 92)
out("TONG HOP THEO HAT GIONG HUAN LUYEN (cach chia du lieu giu nguyen)")
out("=" * 92)
if OUT_CT.exists() and Path(RES / "caotuoi_tanso.csv").exists():
    c42 = pd.read_csv(RES / "caotuoi_tanso.csv")
    c42 = c42[c42.tan_so_hz.isin([10, 50])].assign(seed=42)
    ct = pd.concat([c42[["seed", "mo_hinh", "tan_so_hz", "SE06_phat_hien", "SE06_bo_sot",
                         "SE06_canh_bao_sai", "ADL_canh_bao_sai", "ADL_gio",
                         "ADL_canh_bao_sai_moi_gio"]], pd.read_csv(OUT_CT)])
    out("\n(A) Nhom cao tuoi — mo hinh INT8, nguong 0,5")
    out(ct.sort_values(["mo_hinh", "tan_so_hz", "seed"]).round(3).to_string(index=False))
    g = ct.groupby(["mo_hinh", "tan_so_hz"]).agg(
        so_hat_giong=("seed", "count"),
        SE06_tb=("SE06_phat_hien", "mean"), SE06_min=("SE06_phat_hien", "min"),
        SE06_max=("SE06_phat_hien", "max"),
        ADL_FA_tb=("ADL_canh_bao_sai", "mean"), ADL_FA_min=("ADL_canh_bao_sai", "min"),
        ADL_FA_max=("ADL_canh_bao_sai", "max"),
        ADL_FA_gio_tb=("ADL_canh_bao_sai_moi_gio", "mean"))
    out("\n  Tom tat (SE06: so cu nga phat hien tren 75; ADL: canh bao sai trong ~5 gio)")
    out(g.round(2).to_string())
tables = {}
for fs in [10, 50]:
    if not (OUT_LOSO[fs].exists() and REF42[fs].exists()):
        continue
    lo = pd.concat([pd.read_csv(REF42[fs]).assign(seed=42), pd.read_csv(OUT_LOSO[fs])])
    g = lo.groupby("seed").agg(so_vong=("subject", "count"),
                               do_nhay_cua_so=("sensitivity", "mean"),
                               precision_cua_so=("precision", "mean"),
                               do_nhay_su_kien=("event_recall", "mean"),
                               bo_sot=("missed", "sum"), canh_bao_sai=("false_alarms", "sum"),
                               fa_moi_gio=("fa_per_hour", "mean"))
    tables[fs] = g
    out(f"\n(B) B1 o {fs} Hz, LOSO 23 vong nhom SA (dau phay dong, nguong 0,5)")
    out(g.round(4).to_string())
    full = g[g.so_vong == 23]
    if len(full) > 1:
        out(f"\n  Tren {len(full)} hat giong du 23 vong: do nhay su kien "
            f"{full.do_nhay_su_kien.mean():.4f} (min {full.do_nhay_su_kien.min():.4f}, "
            f"max {full.do_nhay_su_kien.max():.4f}) | bo sot TB {full.bo_sot.mean():.2f} "
            f"| canh bao sai TB {full.canh_bao_sai.mean():.2f} | moi gio "
            f"{full.fa_moi_gio.mean():.2f} (min {full.fa_moi_gio.min():.2f}, "
            f"max {full.fa_moi_gio.max():.2f})")
if 10 in tables and 50 in tables:
    a, b = tables[10], tables[50]
    ok = [s for s in a.index if s in b.index and a.so_vong[s] == 23 and b.so_vong[s] == 23]
    if ok:
        out("\n(C) So sanh GHEP CAP theo hat giong: B1 10 Hz so voi B1 50 Hz")
        for s in ok:
            out(f"  hat giong {s:>2}: bo sot {int(a.bo_sot[s]):2d} vs {int(b.bo_sot[s]):2d} "
                f"| canh bao sai {int(a.canh_bao_sai[s]):2d} vs {int(b.canh_bao_sai[s]):2d} "
                f"| do nhay su kien {a.do_nhay_su_kien[s]:.4f} vs {b.do_nhay_su_kien[s]:.4f}")
        A, B = a.loc[ok], b.loc[ok]
        out(f"  Trung binh: bo sot {A.bo_sot.mean():.2f} vs {B.bo_sot.mean():.2f} "
            f"| canh bao sai {A.canh_bao_sai.mean():.2f} vs {B.canh_bao_sai.mean():.2f} "
            f"| 10 Hz bo sot it hon o {int((A.bo_sot < B.bo_sot).sum())}/{len(ok)} hat giong, "
            f"bao sai it hon o {int((A.canh_bao_sai < B.canh_bao_sai).sum())}/{len(ok)}")
out("  Doi chieu phan tang 50 Hz (mot lan chay): 0,9872, bo sot 22, 25 canh bao sai (1,49 moi gio)")
(RES / "hatgiong_tonghop.txt").write_text("\n".join(L), encoding="utf-8")
print(f"\nDa luu results/hatgiong_*.csv, hatgiong_tonghop.txt ({(time.time()-t0)/60:.0f} phut)")
