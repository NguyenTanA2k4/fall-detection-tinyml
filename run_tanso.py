"""
RQ1: quet tan so lay mau. Do nhay va canh bao sai cua B1 / B2 theo tan so.

Giu nguyen moi thu khac nhu ket qua chinh (run_baseline_b1.py):
  - cua so 2,0 s, buoc nhay 1,0 s, bien nhan duong +-0,5 s quanh dinh SMV
  - LOSO 23 vong tren nhom SA, 3 doi tuong SA lam kiem dinh moi vong
  - kien truc B1 / B2 giu nguyen (kernel 5 mau, 3 lan gop 2), nguong co dinh 0,5
  - danh gia muc su kien bang event_metrics_v2 (delta 1 s, tro 5 s)
Chi doi tan so lay mau: tin hieu 200 Hz duoc ha bang ham downsample()
(scipy decimate, loc FIR) voi he so 200 / tan so.

Luu y khi doc ket qua: kernel 5 mau tuong ung 0,5 s o 10 Hz nhung 0,05 s
o 100 Hz; tuc la thay doi tan so dong thoi thay doi truong nhin cua mo hinh.

Chay (Anaconda Prompt, env fall, o thu muc goc du an):
    python run_tanso.py                          # mac dinh: B1 roi B2, 10/20/25/100 Hz
    python run_tanso.py --model B1 --tanso 10 25 # chay mot phan
    python run_tanso.py --folds 2                # chay thu nhanh 2 vong
Chay lai lenh cu se BO QUA cac vong da xong (doc tu tep _loso.csv), nen co the
dung giua chung bang Ctrl+C roi chay tiep.

50 Hz da co trong results/b1|b2_bs256_s42_fixthr0.5_evv2_summary.json (cung
quy trinh); them 50 vao --tanso neu muon chay lai de doi chieu do lap lai.
"""
import sys, json, time, argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.parse_sisfall import parse_filename, read_trial
from data.windowing import downsample, make_windows
from data.splits import loso_folds, pick_val_subjects, assert_no_leakage
from models.cnn import build_cnn1d, build_ds_cnn
from train_utils import normalize, compile_and_fit
from metrics import window_metrics, event_metrics_v2

ap = argparse.ArgumentParser()
ap.add_argument("--model", nargs="+", default=["B1", "B2"], choices=["B1", "B2"])
ap.add_argument("--tanso", nargs="+", type=int, default=[10, 20, 25, 100])
ap.add_argument("--folds", type=int, default=0, help="0 = du 23 vong")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--delta_s", type=float, default=1.0)
ap.add_argument("--refractory_s", type=float, default=5.0)
args = ap.parse_args()

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS_IN = cfg["sampling"]["original_hz"]
WIN_S = cfg["window"]["seconds"]
OVERLAP = cfg["window"]["overlap"]
MARGIN_S = cfg["window"]["label_margin_s"]
ROOT = Path(cfg["data"]["root"])
OUT = Path(cfg["data"]["out_dir"]); OUT.mkdir(parents=True, exist_ok=True)
Path("results").mkdir(exist_ok=True)

for fs in args.tanso:
    if FS_IN % fs:
        sys.exit(f"Tan so {fs} Hz khong phai uoc cua {FS_IN} Hz")
    if int(WIN_S * fs) < 16:
        sys.exit(f"Tan so {fs} Hz cho cua so qua ngan cho 3 lan gop")


def du_lieu(fs):
    """Dung (hoac doc lai) tap cua so o tan so fs. Cung cach voi build_dataset.py."""
    win = int(WIN_S * fs)
    hop = int(win * (1 - OVERLAP))
    margin = int(MARGIN_S * fs)
    path = OUT / f"sisfall_{fs}hz_w{win}_m{margin}.npz"
    if not path.exists():
        print(f"  Dung du lieu {fs} Hz (lan dau, mat vai phut) ...")
        files = [dict(m, path=p) for p in ROOT.rglob("*.txt")
                 if (m := parse_filename(p))]
        Xs, ys, subs, trials, wpos = [], [], [], [], []
        for m in files:
            d = read_trial(m["path"])
            if len(d) < FS_IN:
                continue
            acc = downsample(d[:, 0:3], FS_IN // fs)
            X, yy, pos = make_windows(acc, win, hop, m["label"] == 1, margin, fs)
            if len(X) == 0:
                continue
            Xs.append(X); ys.append(yy); wpos.append(pos)
            subs.append(np.full(len(X), m["subject"]))
            trials.append(np.full(len(X), f'{m["activity"]}_{m["subject"]}_{m["trial"]}'))
        np.savez_compressed(path, X=np.concatenate(Xs), y=np.concatenate(ys),
                            subject=np.concatenate(subs),
                            trial_id=np.concatenate(trials),
                            win_start=np.concatenate(wpos))
    d = np.load(path, allow_pickle=True)
    return win, margin, d["X"], d["y"], d["subject"], d["trial_id"], d["win_start"]


def macs(model):
    """So phep nhan cong; kiem tra SeparableConv1D TRUOC Conv1D."""
    tot = 0
    for l in model.layers:
        if isinstance(l, tf.keras.layers.SeparableConv1D):
            k, oL, oC = l.kernel_size[0], l.output_shape[1], l.output_shape[2]
            iC, dm = l.input_shape[2], l.depth_multiplier
            tot += oL * (k * iC * dm + iC * dm * oC)
        elif isinstance(l, tf.keras.layers.Conv1D):
            k, oL, oC = l.kernel_size[0], l.output_shape[1], l.output_shape[2]
            tot += oL * k * l.input_shape[2] * oC
        elif isinstance(l, tf.keras.layers.Dense):
            tot += l.input_shape[-1] * l.units
    return tot


t_all = time.time()
for model_name in args.model:
    build = build_cnn1d if model_name == "B1" else build_ds_cnn
    for fs in args.tanso:
        win, margin, X, y, subject, trial_id, win_start = du_lieu(fs)
        tmp = build((win, 3))
        n_par, n_mac = tmp.count_params(), macs(tmp)
        del tmp; tf.keras.backend.clear_session()
        print(f"\n=== {model_name} | {fs} Hz | cua so {win} mau | bien nhan {margin} mau "
              f"| {len(X):,} cua so, {int(y.sum()):,} duong ({y.mean()*100:.2f} %) "
              f"| {n_par:,} tham so | {n_mac:,} MAC ===")

        out_csv = Path(f"results/tanso_{model_name.lower()}_{fs}hz_loso.csv")
        done = set(pd.read_csv(out_csv).subject) if out_csv.exists() else set()
        folds = list(loso_folds(subject, "SA"))
        if args.folds:
            folds = folds[:args.folds]

        t0 = time.time()
        for i, (held, tr, te) in enumerate(folds, 1):
            if held in done:
                continue
            assert_no_leakage(subject, tr, te, trial_id, name=held)
            assert not any(s.startswith("SE") for s in np.unique(subject[tr])), \
                "Co du lieu SE trong tap huan luyen"
            val_subs = pick_val_subjects(subject[tr], cfg["split"]["n_val_subjects"],
                                         args.seed)
            val = np.isin(subject, list(val_subs)) & tr
            fit = tr & ~val
            Xtr, (Xva, Xte), _ = normalize(X[fit], [X[val], X[te]])

            m = compile_and_fit(build((win, 3)), Xtr, y[fit], Xva, y[val],
                                epochs=args.epochs, bs=args.bs, seed=args.seed)
            p_te = m.predict(Xte, verbose=0).ravel()
            pred = (p_te >= args.thr).astype(int)
            wm = window_metrics(y[te], pred)
            em = event_metrics_v2(y[te], pred, trial_id[te], win_start[te],
                                  win, fs, args.delta_s, args.refractory_s)
            row = {"model": model_name, "fs": fs, "subject": held,
                   **{k: wm[k] for k in ["sensitivity", "specificity", "precision",
                                         "f1", "mcc", "tp", "fp", "fn"]},
                   **{k: em[k] for k in ["event_recall", "event_precision",
                                         "event_f1", "detected", "missed",
                                         "false_alarms", "recorded_hours",
                                         "fa_per_hour"]}}
            pd.DataFrame([row]).to_csv(out_csv, mode="a", index=False,
                                       header=not out_csv.exists(),
                                       encoding="utf-8-sig")
            print(f"  [{i}/{len(folds)}] {held} | sens {wm['sensitivity']:.3f} "
                  f"| ev_recall {em['event_recall']:.3f} | FA/h {em['fa_per_hour']:.2f} "
                  f"| {time.time() - t0:.0f}s")
            tf.keras.backend.clear_session()

        res = pd.read_csv(out_csv)
        summ = {
            "model": model_name, "fs": fs, "win": win, "margin": margin,
            "n_windows": int(len(X)), "pos_rate": float(y.mean()),
            "params": int(n_par), "macs": int(n_mac), "n_folds": int(len(res)),
            **{f"{c}_mean": float(res[c].mean()) for c in
               ["sensitivity", "specificity", "precision", "f1", "mcc",
                "event_recall", "event_precision", "event_f1", "fa_per_hour"]},
            **{f"{c}_std": float(res[c].std()) for c in
               ["sensitivity", "precision", "event_recall"]},
            "total_events": int(res.detected.sum() + res.missed.sum()),
            "total_missed": int(res.missed.sum()),
            "total_false_alarms": int(res.false_alarms.sum()),
            "total_recorded_hours": float(res.recorded_hours.sum()),
        }
        json.dump(summ, open(f"results/tanso_{model_name.lower()}_{fs}hz_summary.json",
                             "w"), indent=2)

# ---------- Tong hop moi tan so da co (ke ca 50 Hz tu ket qua chinh) ----------
rows = []
for f in sorted(Path("results").glob("tanso_*_summary.json")):
    rows.append(json.load(open(f)))
for mn in ["B1", "B2"]:
    if any(r["model"] == mn and r["fs"] == 50 for r in rows):
        continue
    p = Path(f"results/{mn.lower()}_bs256_s42_fixthr0.5_evv2_summary.json")
    if p.exists():
        d = json.load(open(p))
        rows.append({"model": mn, "fs": 50, "win": 100, "macs": None,
                     "params": d["params"], "n_folds": d["n_folds"],
                     "nguon": p.name,
                     **{k: d[k] for k in d if k.endswith("_mean") or k.endswith("_std")},
                     "total_events": d["total_events"], "total_missed": d["total_missed"],
                     "total_false_alarms": d["total_false_alarms"],
                     "total_recorded_hours": d["total_recorded_hours"]})
if rows:
    t = pd.DataFrame(rows).sort_values(["model", "fs"])
    t.to_csv("results/tanso_tonghop.csv", index=False, encoding="utf-8-sig")
    cols = ["model", "fs", "win", "macs", "n_folds", "sensitivity_mean",
            "precision_mean", "event_recall_mean", "event_precision_mean",
            "fa_per_hour_mean", "total_missed", "total_false_alarms"]
    print("\n" + "=" * 100)
    print("TONG HOP THEO TAN SO LAY MAU (LOSO nhom SA, dinh nghia su kien chat)")
    print("=" * 100)
    print(t[[c for c in cols if c in t.columns]].round(4).to_string(index=False))
    print("\nDa luu results/tanso_tonghop.csv")
print(f"Tong thoi gian: {(time.time() - t_all) / 60:.0f} phut")
