"""In toan bo so lieu tu file ket qua, de doi chieu khi viet bao cao."""
import json, glob
import pandas as pd

print("=" * 78)
print("BASELINE — tu cac tep *_evv2_summary.json")
print("=" * 78)
for f in sorted(glob.glob("results/*evv2_summary.json")):
    d = json.load(open(f))
    print(f"\n--- {d['model']} ({f}) ---")
    for k, v in d.items():
        if isinstance(v, float):
            print(f"  {k:26s} = {v:.4f}")
        else:
            print(f"  {k:26s} = {v}")

COLS = ["activation_rate", "tier1_sens_test", "win_sens", "win_prec",
        "event_recall", "event_precision", "fa_per_hour",
        "cost_avg", "cost_lientuc"]

print("\n" + "=" * 78)
print("KIEN TRUC PHAN TANG — tu cac tep cascade_v2_*")
print("=" * 78)
for t in ["dscnn_nho", "nguong"]:
    p = f"results/cascade_v2_{t}_f23_s42.csv"
    try:
        g = pd.read_csv(p).groupby("target_sens_val").mean(numeric_only=True)
        have = [c for c in COLS if c in g.columns]
        print(f"\n--- Tang loc: {t} ---")
        print(g[have].round(4).to_string())
    except Exception as e:
        print(f"\n--- {t}: khong doc duoc ({e})")

print("\n" + "=" * 78)
print("TIA — tu cac tep prune_*")
print("=" * 78)
for f in sorted(glob.glob("results/prune_*_agg.csv")):
    print(f"\n--- {f} ---")
    print(pd.read_csv(f).round(4).to_string(index=False))

print("\n" + "=" * 78)
print("LUONG TU HOA — tu cac tep quant_*_agg.csv")
print("=" * 78)
for f in sorted(glob.glob("results/quant_*_agg.csv")):
    print(f"\n--- {f} ---")
    print(pd.read_csv(f).round(4).to_string(index=False))
print("\n" + "=" * 78)
print("NHOM CAO TUOI — tu results/caotuoi_summary.json (run_caotuoi.py)")
print("=" * 78)
try:
    d = json.load(open("results/caotuoi_summary.json", encoding="utf-8"))
    for k in ["kiem_dinh_SA", "nguong_b0", "nguong_tang_loc_da_nap",
              "nguong_tang_loc_tinh_lai_tren_kiem_dinh", "so_cua_so",
              "ti_le_kich_hoat", "doi_chieu_ADL_SA_LOSO_float"]:
        print(f"  {k:40s} = {d[k]}")
    print(pd.DataFrame(d["ket_qua"]).set_index("phuong_an").T.round(4).to_string())
except Exception as e:
    print(f"  khong doc duoc ({e})")
