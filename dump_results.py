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

print("\n" + "=" * 78)
print("PHAN TANG LAN 2 (co moc B1 lien tuc cung lan huan luyen) — cascade_v2_*_lan2*")
print("=" * 78)
for t in ["dscnn_nho", "nguong"]:
    p = f"results/cascade_v2_{t}_f23_s42_lan2.csv"
    try:
        g = pd.read_csv(p).groupby("target_sens_val").mean(numeric_only=True)
        have = [c for c in COLS if c in g.columns]
        print(f"\n--- Tang loc: {t} ---")
        print(g[have].round(4).to_string())
        b = pd.read_csv(p.replace(".csv", "_b1lientuc.csv"))
        m = b.mean(numeric_only=True)
        print(f"  B1 lien tuc cung lan: win_sens {m.win_sens:.4f} | win_prec {m.win_prec:.4f} "
              f"| event_recall {m.event_recall:.4f} | event_precision {m.event_precision:.4f} "
              f"| fa_per_hour {m.fa_per_hour:.4f} | bo sot {int(b.missed.sum())} "
              f"/ {int(b.detected.sum() + b.missed.sum())} | canh bao sai {int(b.false_alarms.sum())}")
        r = pd.read_csv(p)
        for tg, sub in r.groupby("target_sens_val"):
            print(f"  muc {tg}: bo sot {int(sub.missed.sum())} | canh bao sai {int(sub.false_alarms.sum())}")
    except Exception as e:
        print(f"\n--- {t} lan 2: chua co ({e})")

print("\n" + "=" * 78)
print("TAN SO LAY MAU (RQ1) — results/tanso_tonghop.csv (run_tanso.py)")
print("=" * 78)
try:
    print(pd.read_csv("results/tanso_tonghop.csv").round(4).T.to_string())
except Exception as e:
    print(f"  chua co ({e})")

print("\n" + "=" * 78)
print("TAN SO LAY MAU TREN THIET BI — results/esp32_measurements/tanso_bench.txt")
print("(fall_bench, CHE_DO_TANSO, 160 MHz, ESP-NN; trung binh 3 luot x 200 lan)")
print("=" * 78)
try:
    import io, numpy as np
    L = [l for l in open("results/esp32_measurements/tanso_bench.txt", encoding="utf-8")
         if l.startswith("TANSO,")]
    d = pd.read_csv(io.StringIO("".join(L)),
                    names="x,lap,ten,fs,win,mac,tep,arena,tb,mn,mx,golden".split(","))
    g = d.groupby(["ten", "fs", "mac", "tep", "arena", "golden"], sort=False).agg(
        tb_us=("tb", "mean"), lech_luot_pct=("tb", lambda v: (v.max() - v.min()) / v.mean() * 100),
        min_us=("mn", "min"), max_us=("mx", "max")).reset_index()
    g["arena_kb"] = g.arena / 1024
    print(g.round(2).to_string(index=False))
    for fam, names in [("B1", ["b1_10hz", "b1_20hz", "b1_25hz", "tang2_b1", "b1_100hz"]),
                       ("B2", ["b2_10hz", "b2_20hz", "b2_25hz", "b2_doclap", "b2_100hz"])]:
        s = g.set_index("ten").loc[names]
        b, a = np.polyfit(s.mac, s.tb_us, 1); pred = a + b * s.mac
        r2 = 1 - ((s.tb_us - pred) ** 2).sum() / ((s.tb_us - s.tb_us.mean()) ** 2).sum()
        print(f"\n  {fam}: do tre = {a:.1f} us + {b*1000:.3f} ns x MAC | R2 = {r2:.5f} "
              f"| sai lech lon nhat {((pred - s.tb_us) / s.tb_us * 100).abs().max():.2f} %")
        ref = s.loc[names[3]]
        for n in names:
            r = s.loc[n]
            print(f"    {n:10s} {int(r.fs):4d} Hz | MAC giam {ref.mac / r.mac:5.2f} lan so voi 50 Hz "
                  f"| do tre giam {ref.tb_us / r.tb_us:5.2f} lan | phan co dinh {a / r.tb_us * 100:5.1f} %")
except Exception as e:
    print(f"  chua co ({e})")

print("\n" + "=" * 78)
print("NHOM CAO TUOI THEO TAN SO — results/caotuoi_tanso.csv (run_caotuoi_tanso.py)")
print("=" * 78)
try:
    print(pd.read_csv("results/caotuoi_tanso.csv").round(4).to_string(index=False))
except Exception as e:
    print(f"  chua co ({e})")

print("\n" + "=" * 78)
print("NHIEU HAT GIONG — results/hatgiong_tonghop.txt (run_hatgiong.py)")
print("=" * 78)
try:
    print(open("results/hatgiong_tonghop.txt", encoding="utf-8").read())
except Exception as e:
    print(f"  chua co ({e})")

print("\n" + "=" * 78)
print("PHAN TANG NHIEU HAT GIONG — results/hatgiong_phantang_tonghop.txt")
print("=" * 78)
try:
    print(open("results/hatgiong_phantang_tonghop.txt", encoding="utf-8").read())
except Exception as e:
    print(f"  chua co ({e})")

print("\n" + "=" * 78)
print("B1 10 Hz FP32 va INT8 — results/int8_10hz_tonghop.txt (run_int8_10hz.py)")
print("=" * 78)
try:
    print(open("results/int8_10hz_tonghop.txt", encoding="utf-8").read())
except Exception as e:
    print(f"  chua co ({e})")

print("\n" + "=" * 78)
print("NANG LUONG — results/esp32_measurements/power_bench.txt (power_bench, INA219)")
print("=" * 78)
try:
    import io
    txt = open("results/esp32_measurements/power_bench.txt", encoding="utf-8").read()
    raw = txt.split("--- DU LIEU THO")[1].split("\n", 1)[1].split("\n\n")[0]
    d = pd.read_csv(io.StringIO(raw))
    g = d.groupby("ten", sort=False).agg(I_mA=("mean_mA", "mean"), V=("mean_V", "mean"),
                                         P_mW=("P_mW", "mean"), P_min=("P_mW", "min"), P_max=("P_mW", "max"),
                                         n=("n_suyluan", "mean"), busy=("busy_us", "mean"), dur=("dur_ms", "mean"))
    P0 = g.P_mW["nen_khong_suy_luan"]
    g["dP_mW"] = g.P_mW - P0
    g["t_us"] = g.busy / g.n
    g["P_ban_mW"] = g.dP_mW / (g.busy / 1000 / g.dur)
    g["E_uJ"] = g.dP_mW * g.dur / g.n
    g["pin_gio"] = 2000 * 3.7 * 0.85 / g.P_mW
    print(f"  so ban ghi: {len(d)} / 33 | dong nen {g.I_mA['nen_khong_suy_luan']:.2f} mA o {g.V['nen_khong_suy_luan']:.3f} V")
    print(g[["I_mA", "P_mW", "P_min", "P_max", "dP_mW", "P_ban_mW", "t_us", "E_uJ", "pin_gio"]].round(3).to_string())
    E = g.E_uJ
    for r in (0.0463, 0.0481, 0.0500):
        ept = E["lien_tuc_tang_loc"] + r * E["lien_tuc_B1"]
        print(f"  phan tang r={r*100:.2f} %: E = {ept:.1f} uJ/cua so | giam {E['lien_tuc_B1']/ept:.2f} lan so voi B1 "
              f"| B1 10 Hz / phan tang = {E['lien_tuc_B1_10Hz']/ept:.2f}")
    print(f"  50 -> 10 Hz: B1 giam {E['lien_tuc_B1']/E['lien_tuc_B1_10Hz']:.2f} lan, "
          f"B2 giam {E['lien_tuc_B2']/E['lien_tuc_B2_10Hz']:.2f} lan")
    print("  nen theo lan lap (mW):", d[d["mode"] == 0].P_mW.tolist(), "-> lan dau thap hon, xem ch4b")
except Exception as e:
    print(f"  chua co ({e})")
