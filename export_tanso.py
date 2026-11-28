"""
RQ1 tren thiet bi: xuat B1 va B2 o cac tan so lay mau 10 / 20 / 25 / 100 Hz
de do do tre va vung nho tren ESP32-S3 (50 Hz da co: tang2_b1, b2_doclap).

Cach huan luyen giong export_models.py:
  - toan bo nhom SA, tru 3 doi tuong tach lam kiem dinh cho dung som
  - chuan hoa tinh tren tap huan luyen
  - luong tu hoa INT8 toan phan, tap dai dien 300 mau co ca hai lop
Day la buoc TRIEN KHAI de do tai nguyen. Chi so chat luong cua tung tan so
lay tu run_tanso.py (LOSO), KHONG lay tu day.
Trong so khong anh huong do tre cua nhan INT8; huan luyen that chi de golden
vector co y nghia.

Sinh ra:
  deploy/tanso/<ten>.tflite, <ten>_model.cc/.h, <ten>_meta.json
  deploy/tanso/tanso_models.h     bang mo hinh + golden vector cho firmware
Neu co thu muc firmware (mac dinh C:/esp/projects/fall_bench/main) thi chep
luon cac tep .cc/.h vao do.

Chay (Anaconda Prompt, env fall, thu muc goc du an):
    python export_tanso.py                     # B1, B2 o 10/20/25/100 Hz (~20-40 phut)
    python export_tanso.py --tanso 10 20       # chi mot phan
"""
import sys, json, time, shutil, argparse
from pathlib import Path

import numpy as np
import yaml
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.parse_sisfall import parse_filename, read_trial
from data.windowing import downsample, make_windows
from data.splits import pick_val_subjects
from models.cnn import build_cnn1d, build_ds_cnn
from train_utils import compile_and_fit
from metrics import window_metrics
from optimize.quantize import convert_int8_full, tflite_predict, arena_size_bytes

ap = argparse.ArgumentParser()
ap.add_argument("--model", nargs="+", default=["B1", "B2"], choices=["B1", "B2"])
ap.add_argument("--tanso", nargs="+", type=int, default=[10, 20, 25, 100])
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--n_golden", type=int, default=4)
ap.add_argument("--fw_dir", default="C:/esp/projects/fall_bench/main")
args = ap.parse_args()

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS_IN = cfg["sampling"]["original_hz"]
WIN_S = cfg["window"]["seconds"]
OVERLAP = cfg["window"]["overlap"]
MARGIN_S = cfg["window"]["label_margin_s"]
ROOT = Path(cfg["data"]["root"])
DATA = Path(cfg["data"]["out_dir"])
OUT = Path("deploy/tanso"); OUT.mkdir(parents=True, exist_ok=True)

BUILD = {"B1": build_cnn1d, "B2": build_ds_cnn}


def du_lieu(fs):
    """Doc tap cua so o tan so fs (run_tanso.py da tao san); neu chua co thi dung."""
    win = int(WIN_S * fs)
    hop = int(win * (1 - OVERLAP))
    margin = int(MARGIN_S * fs)
    path = DATA / f"sisfall_{fs}hz_w{win}_m{margin}.npz"
    if not path.exists():
        print(f"  Dung du lieu {fs} Hz ...")
        Xs, ys, subs = [], [], []
        for p in ROOT.rglob("*.txt"):
            m = parse_filename(p)
            if not m:
                continue
            d = read_trial(p)
            if len(d) < FS_IN:
                continue
            acc = downsample(d[:, 0:3], FS_IN // fs)
            X, yy, pos = make_windows(acc, win, hop, m["label"] == 1, margin, fs)
            if len(X) == 0:
                continue
            Xs.append(X); ys.append(yy); subs.append(np.full(len(X), m["subject"]))
        X, y, s = np.concatenate(Xs), np.concatenate(ys), np.concatenate(subs)
    else:
        d = np.load(path, allow_pickle=True)
        X, y, s = d["X"], d["y"], d["subject"]
    return win, X, y, s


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


def to_c_array(blob, name, path_cc, path_h):
    lines = ["  " + ", ".join(f"0x{b:02x}" for b in blob[i:i + 12]) + ","
             for i in range(0, len(blob), 12)]
    path_cc.write_text(
        f'#include "{path_h.name}"\n\n// Kich thuoc: {len(blob):,} byte\n'
        f"alignas(16) const unsigned char {name}[] = {{\n" + "\n".join(lines) +
        f"\n}};\n\nconst unsigned int {name}_len = {len(blob)};\n", encoding="utf-8")
    path_h.write_text(f"#pragma once\n\nextern const unsigned char {name}[];\n"
                      f"extern const unsigned int {name}_len;\n", encoding="utf-8")


def io_params(blob):
    it = tf.lite.Interpreter(model_content=blob); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    return {"input_shape": [int(v) for v in i["shape"]],
            "input_scale": float(i["quantization"][0]),
            "input_zero_point": int(i["quantization"][1]),
            "output_scale": float(o["quantization"][0]),
            "output_zero_point": int(o["quantization"][1])}


t0 = time.time()
entries = []          # (ten, fs, win, macs, n_golden, model_header, ho mo hinh)
golden_lines = []
for fs in args.tanso:
    if FS_IN % fs or int(WIN_S * fs) < 16:
        sys.exit(f"Tan so {fs} Hz khong hop le")
    win, X, y, subject = du_lieu(fs)
    sa = np.array([s.startswith("SA") for s in subject])
    val_subs = pick_val_subjects(subject[sa], cfg["split"]["n_val_subjects"], args.seed)
    val = np.isin(subject, list(val_subs)) & sa
    fit = sa & ~val
    MU = X[fit].mean(axis=(0, 1)); SD = X[fit].std(axis=(0, 1)) + 1e-8
    Xtr, Xva = (X[fit] - MU) / SD, (X[val] - MU) / SD

    for mn in args.model:
        name = f"{mn.lower()}_{fs}hz"
        print("=" * 70)
        print(f"{name}: cua so {win} mau | huan luyen {fit.sum():,} cua so "
              f"| kiem dinh {val.sum():,} ({sorted(val_subs)})")
        m = BUILD[mn]((win, 3))
        n_par, n_mac = m.count_params(), macs(m)
        m = compile_and_fit(m, Xtr, y[fit], Xva, y[val],
                            epochs=args.epochs, bs=args.bs, seed=args.seed)
        blob = convert_int8_full(m, Xtr, y[fit], seed=args.seed)
        iop = io_params(blob)
        assert iop["input_shape"] == [1, win, 3], iop["input_shape"]
        p = tflite_predict(blob, Xva)
        wm = window_metrics(y[val], (p >= 0.5).astype(int))

        (OUT / f"{name}.tflite").write_bytes(blob)
        to_c_array(blob, f"g_{name}", OUT / f"{name}_model.cc", OUT / f"{name}_model.h")
        meta = {"ten": name, "mo_hinh": mn, "tan_so_hz": fs, "cua_so_mau": win,
                "so_tham_so": int(n_par), "so_phep_nhan_cong": int(n_mac),
                "kich_thuoc_tep_byte": len(blob),
                "arena_uoc_luong_kb": round(arena_size_bytes(blob) / 1024, 2),
                "chuan_hoa": {"mean": MU.tolist(), "std": SD.tolist()},
                "luong_tu_hoa": iop,
                "kiem_tra_nhanh_tap_kiem_dinh": {k: round(wm[k], 4) for k in
                                                 ["sensitivity", "specificity", "precision"]},
                "canh_bao": "Ban trien khai de do tai nguyen; chat luong lay tu LOSO (run_tanso.py)."}
        (OUT / f"{name}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
        print(f"  {n_par:,} tham so | {n_mac:,} MAC | tep {len(blob)/1024:.2f} KB "
              f"| kiem tra nhanh sens {wm['sensitivity']:.3f} ({time.time()-t0:.0f}s)")

        rng = np.random.default_rng(args.seed)
        ip, ineg = np.where(y[val] == 1)[0], np.where(y[val] == 0)[0]
        k = args.n_golden // 2
        sel = np.concatenate([rng.choice(ip, k, replace=False),
                              rng.choice(ineg, args.n_golden - k, replace=False)])
        for j, i in enumerate(sel):
            xq = np.clip(np.round(Xva[i] / iop["input_scale"]) + iop["input_zero_point"],
                         -128, 127).astype(np.int8)
            vn = f"g_golden_{name}_{j}"
            golden_lines += [f"// {name} #{j} | nhan that = {int(y[val][i])}",
                             f"const signed char {vn}[] = {{{', '.join(map(str, xq.flatten()))}}};",
                             f"const float {vn}_expected = {float(p[i]):.6f}f;"]
        entries.append((name, fs, win, n_mac, args.n_golden, f"{name}_model.h", mn))
        tf.keras.backend.clear_session()

# Mo hinh doi chieu 50 Hz da nap san (cung firmware, cung lan do)
ref = []
for name, mn, fs, ng in [("tang2_b1", "B1", 50, 8), ("b2_doclap", "B2", 50, 8),
                         ("tang1_dscnn_nho", "T1", 50, 8)]:
    m = (build_cnn1d((100, 3)) if mn == "B1" else
         build_ds_cnn((100, 3)) if mn == "B2" else
         build_ds_cnn((100, 3), n_filters=(8, 16, 16)))
    ref.append((name, fs, 100, macs(m), ng, f"{name}_model.h", mn))
    tf.keras.backend.clear_session()

# ---------- tanso_models.h ----------
allm = sorted(entries + ref, key=lambda e: ({"B1": 0, "B2": 1, "T1": 2}[e[6]], e[1]))
h = ["#pragma once", "// Sinh tu dong boi export_tanso.py. Dung voi CHE_DO_TANSO trong main.cc.",
     "// Phai #include SAU golden_vectors.h (dung golden cua mo hinh 50 Hz).", ""]
h += [f'#include "{e[5]}"' for e in allm]
h += ["", "struct TansoGolden { const signed char *data; float expected; };",
      "struct TansoModel { const char *name; const unsigned char *data; "
      "const unsigned int *len; int fs; int win; long macs; int n_golden; "
      "const TansoGolden *golden; };", ""]
h += golden_lines + [""]
for e in allm:
    h.append(f"static const TansoGolden kG_{e[0]}[] = {{" +
             ", ".join(f"{{g_golden_{e[0]}_{j}, g_golden_{e[0]}_{j}_expected}}"
                       for j in range(e[4])) + "};")
h += ["", "static const TansoModel kTansoModels[] = {"]
h += [f'    {{"{e[0]}", g_{e[0]}, &g_{e[0]}_len, {e[1]}, {e[2]}, {e[3]}L, {e[4]}, kG_{e[0]}}},'
      for e in allm]
h += ["};", "static const int kNumTanso = sizeof(kTansoModels) / sizeof(kTansoModels[0]);", ""]
(OUT / "tanso_models.h").write_text("\n".join(h), encoding="utf-8")

print("=" * 70)
print(f"Da sinh {len(entries)} mo hinh + tanso_models.h trong {OUT}/ ({time.time()-t0:.0f}s)")
fw = Path(args.fw_dir)
if fw.exists():
    for f in OUT.iterdir():
        if f.suffix in (".cc", ".h"):
            shutil.copy2(f, fw / f.name)
    print(f"Da chep cac tep .cc/.h vao {fw}")
else:
    print(f"KHONG thay {fw}: tu chep cac tep .cc/.h trong {OUT} vao fall_bench/main")
