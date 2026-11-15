"""
Danh gia khai quat sang nhom cao tuoi (de cuong muc 6.3, chuong 4 muc 4.1.2).

Hai phan cua giao thuc:
  (1) Vong rieng SE06: SE06 la doi tuong cao tuoi DUY NHAT co du lieu nga
      (75 lan nga, 78 cua so duong). Huan luyen tren nhom SA, kiem tra tren SE06.
  (2) Canh bao sai tren hoat dong thuong ngay (ma D) cua ca 15 doi tuong SE.

Dung DUNG cac mo hinh da nap len ESP32-S3 (deploy/*.tflite, INT8 toan phan).
Cac mo hinh nay huan luyen chi tren nhom SA (export_models.py, export_pruned.py),
nen khong doi tuong SE nao tung xuat hien trong huan luyen hay kiem dinh
-> khong can LOSO, mot lan suy luan la du. Script KIEM TRA dieu nay truoc khi chay.

Nguong (khong chon tren SE):
  B0          : nguong dinh SMV trung binh cua LOSO (results/b0_summary.json)
  B1, B2, tia : 0,5 co dinh, nhu LOSO chinh thuc
  Phan tang   : tang loc dung nguong da nap (meta, 0,357), tang 2 B1 nguong 0,5.
                Script tinh lai nguong tren tap kiem dinh SA (muc tieu 0,98)
                de doi chieu, KHONG dung tap SE.

Cach chay (moi truong conda `fall`, thu muc goc du an):
    python run_caotuoi.py

Sinh ra:
    results/caotuoi_tonghop.csv        chi so theo mo hinh x tap
    results/caotuoi_theo_doituong.csv  canh bao sai theo doi tuong SE
    results/caotuoi_theo_hoatdong.csv  cua so bao sai va ti le kich hoat theo ma D
    results/caotuoi_summary.json
    results/preds_caotuoi.npz          xac suat da tinh (de ve hinh, khong can chay lai)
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
FS = cfg["sampling"]["target_hz"]
WIN = int(cfg["window"]["seconds"] * FS)
MARGIN = int(cfg["window"]["label_margin_s"] * FS)
SEED = cfg["seed"]
DELTA_S, REFRAC_S = 1.0, 5.0
DEP = Path("deploy")
RES = Path("results")

d = np.load(f"data/processed/sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz",
            allow_pickle=True)
X, y = d["X"], d["y"]
subject = d["subject"].astype(str)
activity = d["activity"].astype(str)
trial_id, win_start = d["trial_id"], d["win_start"]
PEAK = np.sqrt((X ** 2).sum(axis=2)).max(axis=1)

# ---------- 1. Dung lai tap huan luyen / kiem dinh nhu export_models.py ----------
sa = np.char.startswith(subject, "SA")
val_subs = pick_val_subjects(subject[sa], cfg["split"]["n_val_subjects"], SEED)
val = np.isin(subject, list(val_subs)) & sa
fit = sa & ~val
MU = X[fit].mean(axis=(0, 1))
SD = X[fit].std(axis=(0, 1)) + 1e-8

se = np.char.startswith(subject, "SE")
assert not (se & (fit | val)).any(), "LOI: doi tuong SE nam trong tap huan luyen"
is_adl = np.char.startswith(activity, "D")
is_fall = np.char.startswith(activity, "F")
se06 = subject == "SE06"
se_adl = se & is_adl
se_neg = se & (y == 0)
assert y[se_adl].sum() == 0, "LOI: co cua so duong trong hoat dong thuong ngay"

MODELS = {"B1": "tang2_b1", "B2": "b2_doclap",
          "tang_loc": "tang1_dscnn_nho", "B1_tia07_cocautruc": "tia07_cocautruc"}
for key, name in MODELS.items():
    meta = json.loads((DEP / f"{name}_meta.json").read_text(encoding="utf-8"))
    assert np.allclose(meta["chuan_hoa"]["mean"], MU, atol=1e-5) and \
           np.allclose(meta["chuan_hoa"]["std"], SD, atol=1e-5), \
        f"LOI: chuan hoa cua {name} khac voi tap huan luyen dung lai"
THR1_META = json.loads((DEP / "tang1_dscnn_nho_meta.json")
                       .read_text(encoding="utf-8"))["nguong_goi_y"]
B0_THR = json.load(open(RES / "b0_summary.json"))["thr_mean"]

print(f"Huan luyen (SA): {fit.sum():,} cua so | kiem dinh SA {sorted(val_subs)}: "
      f"{val.sum():,} cua so")
print(f"Nhom SE: {se.sum():,} cua so | khong doi tuong SE nao trong huan luyen: DUNG")
print(f"  SE06 (vong rieng)         : {se06.sum():,} cua so, {int(y[se06].sum())} duong, "
      f"{len(np.unique(trial_id[se06 & is_fall]))} lan nga")
print(f"  Hoat dong thuong ngay SE  : {se_adl.sum():,} cua so, "
      f"{len(np.unique(trial_id[se_adl]))} lan thu, "
      f"{len(np.unique(subject[se_adl]))} doi tuong")
print(f"  Tap am SE (nhu muc 4.3.5) : {se_neg.sum():,} cua so")
print("Chuan hoa cua ca 4 mo hinh trung khop voi tap huan luyen dung lai\n")

# ---------- 2. Suy luan bang dung tep .tflite da nap ----------
need = val | se
Xn = ((X[need] - MU) / SD).astype(np.float32)
idx_need = np.where(need)[0]
pos_in = {i: k for k, i in enumerate(idx_need)}
sel_val = np.array([pos_in[i] for i in np.where(val)[0]])
sel_se = np.array([pos_in[i] for i in np.where(se)[0]])

prob_val, prob_se = {}, {}
for key, name in MODELS.items():
    blob = (DEP / f"{name}.tflite").read_bytes()
    t1 = time.time()
    p = tflite_predict(blob, Xn)
    prob_val[key], prob_se[key] = p[sel_val], p[sel_se]
    print(f"  Suy luan {name:22s} xong ({time.time()-t1:.0f}s)")

np.savez_compressed(RES / "preds_caotuoi.npz", se_index=np.where(se)[0],
                    **{f"{k}_se": v for k, v in prob_se.items()})


def op_for_target_sens(scores_val, y_val, target):
    """Giong run_cascade_v2.py: nguong cao nhat tren VALIDATION dat do nhay muc tieu."""
    pos = scores_val[y_val == 1]
    return float(np.quantile(pos, 1.0 - target))


thr1_val = op_for_target_sens(prob_val["tang_loc"], y[val], 0.98)
print(f"\nNguong tang loc: da nap {THR1_META} | tinh lai tren kiem dinh SA "
      f"(muc tieu 0,98) = {thr1_val:.4f}")

# ---------- 3. Quyet dinh cua tung phuong an tren nhom SE ----------
ys, sub_s, act_s = y[se], subject[se], activity[se]
tid_s, wst_s = trial_id[se], win_start[se]
fired = prob_se["tang_loc"] >= THR1_META
PRED = {
    "B0 (nguong SMV)": (PEAK[se] > B0_THR).astype(int),
    "B1": (prob_se["B1"] >= 0.5).astype(int),
    "B2": (prob_se["B2"] >= 0.5).astype(int),
    "Phan tang": (fired & (prob_se["B1"] >= 0.5)).astype(int),
    "B1 tia co cau truc 0,7": (prob_se["B1_tia07_cocautruc"] >= 0.5).astype(int),
}
m06 = sub_s == "SE06"
madl = np.char.startswith(act_s, "D")
mneg = ys == 0


def ev(mask, pred):
    return event_metrics_v2(ys[mask], pred[mask], tid_s[mask], wst_s[mask],
                            WIN, FS, DELTA_S, REFRAC_S)


rows = []
for name, pred in PRED.items():
    w06 = window_metrics(ys[m06], pred[m06])
    e06 = ev(m06, pred)
    eadl = ev(madl, pred)
    rows.append({
        "phuong_an": name,
        # (1) vong rieng SE06
        "SE06_do_nhay_cua_so": w06["sensitivity"],
        "SE06_precision_cua_so": w06["precision"],
        "SE06_do_nhay_su_kien": e06["event_recall"],
        "SE06_phat_hien": e06["detected"], "SE06_bo_sot": e06["missed"],
        "SE06_do_chinh_xac_su_kien": e06["event_precision"],
        "SE06_canh_bao_sai": e06["false_alarms"],
        "SE06_canh_bao_sai_moi_gio": e06["fa_per_hour"],
        # (2) hoat dong thuong ngay cua 15 doi tuong SE
        "ADL_cua_so": int(madl.sum()),
        "ADL_cua_so_bao_sai": int(pred[madl].sum()),
        "ADL_ti_le_cua_so_bao_sai": float(pred[madl].mean()),
        "ADL_canh_bao_sai": eadl["false_alarms"],
        "ADL_gio": eadl["recorded_hours"],
        "ADL_canh_bao_sai_moi_gio": eadl["fa_per_hour"],
        # doi chieu B0 o muc 4.3.5: toan bo cua so am cua nhom SE
        "tap_am_SE_cua_so_bao_sai": int(pred[mneg].sum()),
    })
tong = pd.DataFrame(rows)

# ti le kich hoat tang 2 cua phan tang
act_rate = {"SE06": float(fired[m06].mean()),
            "ADL_SE": float(fired[madl].mean()),
            "kiem_dinh_SA": float((prob_val["tang_loc"] >= THR1_META).mean())}

# ---------- 4. Theo doi tuong va theo hoat dong ----------
sub_rows = []
for s in sorted(np.unique(sub_s[madl])):
    m = madl & (sub_s == s)
    r = {"doi_tuong": s, "cua_so": int(m.sum()),
         "gio": ev(m, PRED["B1"])["recorded_hours"]}
    for name, pred in PRED.items():
        r[f"{name} | canh bao sai"] = ev(m, pred)["false_alarms"]
    sub_rows.append(r)
theo_dt = pd.DataFrame(sub_rows)

act_rows = []
for a in sorted(np.unique(act_s[madl])):
    m = madl & (act_s == a)
    r = {"ma": a, "cua_so": int(m.sum()),
         "ti_le_kich_hoat_tang2": float(fired[m].mean())}
    for name, pred in PRED.items():
        r[f"{name} | cua so bao sai"] = int(pred[m].sum())
    act_rows.append(r)
theo_hd = pd.DataFrame(act_rows)

# ---------- 5. Doi chieu: canh bao sai tren ADL cua nhom SA (LOSO, float) ----------
ref = {}
for key in ["b1", "b2"]:
    fa = hrs = 0.0
    ok = True
    for s in sorted(np.unique(subject[sa])):
        f = RES / "preds" / f"{key}_{s}.npy"
        if not f.exists():
            ok = False; break
        yy, pp = np.load(f)
        m = subject == s
        if len(yy) != m.sum() or not np.array_equal(yy.astype(int), y[m]):
            ok = False; break
        a = is_adl[m]
        e = event_metrics_v2(y[m][a], (pp[a] >= 0.5).astype(int), trial_id[m][a],
                             win_start[m][a], WIN, FS, DELTA_S, REFRAC_S)
        fa += e["false_alarms"]; hrs += e["recorded_hours"]
    ref[key.upper()] = {"canh_bao_sai": int(fa), "gio": hrs,
                        "moi_gio": fa / hrs} if ok else None

# ---------- 6. In ket qua ----------
pd.set_option("display.width", 200)
print("\n" + "=" * 90)
print("(1) VONG RIENG SE06 — doi tuong cao tuoi duy nhat co du lieu nga")
print("=" * 90)
c1 = ["phuong_an", "SE06_do_nhay_cua_so", "SE06_do_nhay_su_kien", "SE06_bo_sot",
      "SE06_do_chinh_xac_su_kien", "SE06_canh_bao_sai", "SE06_canh_bao_sai_moi_gio"]
print(tong[c1].round(4).to_string(index=False))

print("\n" + "=" * 90)
print("(2) CANH BAO SAI TREN HOAT DONG THUONG NGAY CUA 15 DOI TUONG SE")
print("=" * 90)
c2 = ["phuong_an", "ADL_cua_so_bao_sai", "ADL_ti_le_cua_so_bao_sai",
      "ADL_canh_bao_sai", "ADL_gio", "ADL_canh_bao_sai_moi_gio",
      "tap_am_SE_cua_so_bao_sai"]
print(tong[c2].round(4).to_string(index=False))
print(f"\n  Doi chieu B0 muc 4.3.5: 1.989 cua so bao sai tren {se_neg.sum():,} cua so am.")
print(f"  Ti le kich hoat tang 2 cua phan tang: SE06 {act_rate['SE06']*100:.2f} % | "
      f"ADL nhom SE {act_rate['ADL_SE']*100:.2f} % | kiem dinh SA "
      f"{act_rate['kiem_dinh_SA']*100:.2f} % (LOSO nhom SA: 4,76 %)")

print("\n--- Doi chieu: canh bao sai tren ADL nhom SA, LOSO 23 vong (mo hinh float) ---")
for k, v in ref.items():
    if v:
        print(f"  {k}: {v['canh_bao_sai']} canh bao / {v['gio']:.2f} gio = "
              f"{v['moi_gio']:.2f} moi gio")
    else:
        print(f"  {k}: khong doc duoc results/preds/ (bo qua)")

print("\n--- Canh bao sai theo doi tuong SE (ADL) ---")
print(theo_dt.round(3).to_string(index=False))
print("\n--- Theo ma hoat dong (ADL nhom SE) ---")
print(theo_hd.round(4).to_string(index=False))

# ---------- 7. Luu ----------
tong.to_csv(RES / "caotuoi_tonghop.csv", index=False, encoding="utf-8-sig")
theo_dt.to_csv(RES / "caotuoi_theo_doituong.csv", index=False, encoding="utf-8-sig")
theo_hd.to_csv(RES / "caotuoi_theo_hoatdong.csv", index=False, encoding="utf-8-sig")
summary = {
    "mo_ta": "Mo hinh trien khai INT8 (deploy/), huan luyen chi tren SA, "
             "danh gia tren nhom SE. Dinh nghia su kien chat (delta 1 s, tro 5 s).",
    "kiem_dinh_SA": sorted(val_subs),
    "nguong_b0": B0_THR, "nguong_tang_loc_da_nap": THR1_META,
    "nguong_tang_loc_tinh_lai_tren_kiem_dinh": thr1_val,
    "so_cua_so": {"SE06": int(se06.sum()), "SE06_duong": int(y[se06].sum()),
                  "ADL_SE": int(se_adl.sum()), "tap_am_SE": int(se_neg.sum())},
    "ti_le_kich_hoat": act_rate,
    "doi_chieu_ADL_SA_LOSO_float": ref,
    "ket_qua": tong.to_dict(orient="records"),
    "thoi_gian_s": round(time.time() - t0),
}
json.dump(summary, open(RES / "caotuoi_summary.json", "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print(f"\nDa luu results/caotuoi_*.csv, caotuoi_summary.json ({time.time()-t0:.0f}s)")
