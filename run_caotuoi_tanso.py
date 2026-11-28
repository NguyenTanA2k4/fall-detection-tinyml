"""
Nhom cao tuoi theo tan so lay mau: B1, B2 o 10 / 20 / 25 / 50 / 100 Hz.

Giong het run_caotuoi.py, chi doi tan so:
  - dung dung tep .tflite INT8 da do tren ESP32-S3
      10/20/25/100 Hz : deploy/tanso/b1_<fs>hz.tflite, b2_<fs>hz.tflite (export_tanso.py)
      50 Hz           : deploy/tang2_b1.tflite, deploy/b2_doclap.tflite (doi chung)
  - cac mo hinh chi huan luyen tren nhom SA -> khong doi tuong SE nao tung duoc
    nhin thay; script KIEM TRA lai dieu nay va kiem tra chuan hoa trung khop
  - nguong 0,5 co dinh, KHONG chon tren SE
  - (1) vong rieng SE06 (doi tuong cao tuoi duy nhat co nga)
    (2) canh bao sai tren hoat dong thuong ngay (ma D) cua 15 doi tuong SE
  - dinh nghia su kien chat (delta 1 s, tro 5 s)

Chay (Anaconda Prompt, env fall, thu muc goc du an), khoang vai phut:
    python run_caotuoi_tanso.py

Sinh ra:
    results/caotuoi_tanso.csv
    results/caotuoi_tanso_theo_doituong.csv
    results/caotuoi_tanso_summary.json
"""
import sys, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.splits import pick_val_subjects
from metrics import window_metrics, event_metrics_v2
from optimize.quantize import tflite_predict

t0 = time.time()
cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
WIN_S = cfg["window"]["seconds"]
MARGIN_S = cfg["window"]["label_margin_s"]
SEED = cfg["seed"]
DATA = Path(cfg["data"]["out_dir"])
DELTA_S, REFRAC_S = 1.0, 5.0
RES = Path("results")
TANSO = [10, 20, 25, 50, 100]


def model_files(fs):
    if fs == 50:
        return {"B1": Path("deploy/tang2_b1"), "B2": Path("deploy/b2_doclap")}
    return {m: Path(f"deploy/tanso/{m.lower()}_{fs}hz") for m in ["B1", "B2"]}


rows, sub_rows = [], []
for fs in TANSO:
    win, margin = int(WIN_S * fs), int(MARGIN_S * fs)
    path = DATA / f"sisfall_{fs}hz_w{win}_m{margin}.npz"
    files = model_files(fs)
    if not path.exists() or not all(Path(f"{p}.tflite").exists() for p in files.values()):
        print(f"[{fs} Hz] BO QUA: thieu {path} hoac tep .tflite")
        continue
    d = np.load(path, allow_pickle=True)
    X, y = d["X"], d["y"]
    subject = d["subject"].astype(str)
    trial_id, win_start = d["trial_id"].astype(str), d["win_start"]
    activity = (d["activity"].astype(str) if "activity" in d.files
                else np.array([t.split("_")[0] for t in trial_id]))

    # dung lai tap huan luyen nhu export_models.py / export_tanso.py
    sa = np.char.startswith(subject, "SA")
    val_subs = pick_val_subjects(subject[sa], cfg["split"]["n_val_subjects"], SEED)
    val = np.isin(subject, list(val_subs)) & sa
    fit = sa & ~val
    MU = X[fit].mean(axis=(0, 1)); SD = X[fit].std(axis=(0, 1)) + 1e-8

    se = np.char.startswith(subject, "SE")
    assert not (se & (fit | val)).any(), "LOI: doi tuong SE nam trong tap huan luyen"
    is_adl = np.char.startswith(activity, "D")
    assert y[se & is_adl].sum() == 0, "LOI: co cua so duong trong hoat dong thuong ngay"

    ys, sub_s, act_s = y[se], subject[se], activity[se]
    tid_s, wst_s = trial_id[se], win_start[se]
    m06 = sub_s == "SE06"
    madl = np.char.startswith(act_s, "D")
    Xn = ((X[se] - MU) / SD).astype(np.float32)

    def ev(mask, pred):
        return event_metrics_v2(ys[mask], pred[mask], tid_s[mask], wst_s[mask],
                                win, fs, DELTA_S, REFRAC_S)

    print(f"[{fs} Hz] cua so {win} mau | kiem dinh SA {sorted(val_subs)} | SE: {se.sum():,} cua so, "
          f"SE06 {int(ys[m06].sum())} duong, ADL {int(madl.sum()):,} cua so")
    for mn, p in files.items():
        meta = json.loads(Path(f"{p}_meta.json").read_text(encoding="utf-8"))
        assert np.allclose(meta["chuan_hoa"]["mean"], MU, atol=1e-5) and \
               np.allclose(meta["chuan_hoa"]["std"], SD, atol=1e-5), \
            f"LOI: chuan hoa cua {p.name} khac voi tap huan luyen dung lai"
        prob = tflite_predict(Path(f"{p}.tflite").read_bytes(), Xn)
        pred = (prob >= 0.5).astype(int)
        w06, e06, eadl = window_metrics(ys[m06], pred[m06]), ev(m06, pred), ev(madl, pred)
        rows.append({
            "mo_hinh": mn, "tan_so_hz": fs, "tep": p.name,
            "SE06_do_nhay_cua_so": w06["sensitivity"],
            "SE06_do_nhay_su_kien": e06["event_recall"],
            "SE06_phat_hien": e06["detected"], "SE06_bo_sot": e06["missed"],
            "SE06_do_chinh_xac_su_kien": e06["event_precision"],
            "SE06_canh_bao_sai": e06["false_alarms"],
            "ADL_cua_so_bao_sai": int(pred[madl].sum()),
            "ADL_canh_bao_sai": eadl["false_alarms"],
            "ADL_gio": eadl["recorded_hours"],
            "ADL_canh_bao_sai_moi_gio": eadl["fa_per_hour"],
        })
        for s in sorted(np.unique(sub_s[madl])):
            m = madl & (sub_s == s)
            sub_rows.append({"mo_hinh": mn, "tan_so_hz": fs, "doi_tuong": s,
                             "canh_bao_sai": ev(m, pred)["false_alarms"]})
        print(f"   {mn}: SE06 {e06['detected']}/{e06['detected'] + e06['missed']} su kien "
              f"| ADL {eadl['false_alarms']} canh bao sai / {eadl['recorded_hours']:.2f} gio "
              f"= {eadl['fa_per_hour']:.2f} moi gio")

tong = pd.DataFrame(rows).sort_values(["mo_hinh", "tan_so_hz"])
theo_dt = pd.DataFrame(sub_rows).pivot_table(index="doi_tuong",
                                             columns=["mo_hinh", "tan_so_hz"],
                                             values="canh_bao_sai")

pd.set_option("display.width", 220)
print("\n" + "=" * 100)
print("NHOM CAO TUOI THEO TAN SO LAY MAU — mo hinh INT8 da do tren ESP32-S3, nguong 0,5")
print("=" * 100)
c = ["mo_hinh", "tan_so_hz", "SE06_do_nhay_su_kien", "SE06_bo_sot",
     "SE06_do_chinh_xac_su_kien", "SE06_canh_bao_sai", "ADL_cua_so_bao_sai",
     "ADL_canh_bao_sai", "ADL_gio", "ADL_canh_bao_sai_moi_gio"]
print(tong[c].round(4).to_string(index=False))
print("\n--- Canh bao sai tren ADL theo doi tuong SE ---")
print(theo_dt.to_string())
print("\n  Doi chieu run_caotuoi.py (50 Hz): B1 6 canh bao (1,20/gio), B2 77 (15,39/gio), "
      "phan tang 6 (1,20/gio); SE06: B1 69/75, B2 74/75.")

tong.to_csv(RES / "caotuoi_tanso.csv", index=False, encoding="utf-8-sig")
theo_dt.to_csv(RES / "caotuoi_tanso_theo_doituong.csv", encoding="utf-8-sig")
json.dump({"mo_ta": "B1, B2 INT8 (deploy/tanso + deploy 50 Hz) tren nhom SE theo tan so; "
                    "nguong 0,5; su kien chat (delta 1 s, tro 5 s).",
           "ket_qua": tong.to_dict(orient="records"),
           "thoi_gian_s": round(time.time() - t0)},
          open(RES / "caotuoi_tanso_summary.json", "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print(f"\nDa luu results/caotuoi_tanso*.csv, caotuoi_tanso_summary.json ({time.time()-t0:.0f}s)")
