"""
Xuat hai mo hinh B1 da tia o ti le 0,7 de do do tre tren ESP32-S3
(phan do tre cua gia thuyet H3).

    tia07_khongcautruc : tia theo phan tu, 70 % trong so ve 0, hinh dang giu nguyen
    tia07_cocautruc    : tia theo bo loc, bo 70 % bo loc, mo hinh nho that

Cach huan luyen giong het export_models.py (cung tap huan luyen, cung tap
kiem dinh, cung chuan hoa), va cach tia giong het run_prune.py.
Day la buoc TRIEN KHAI, khong phai danh gia: chi so chat luong lay tu LOSO.

Sinh ra trong deploy/:
    tia07_*.tflite, tia07_*_model.cc/.h, tia07_*_meta.json
    golden_vectors_tia.h      (tep rieng, KHONG ghi de golden_vectors.h)

Cach chay (moi truong conda `fall`):
    python export_pruned.py
"""
import sys, json, time, argparse
from pathlib import Path

import numpy as np
import yaml
import tensorflow as tf
import tensorflow_model_optimization as tfmot

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.splits import pick_val_subjects
from models.cnn import build_cnn1d
from train_utils import compile_and_fit, class_weights
from metrics import window_metrics
from optimize.quantize import convert_int8_full, tflite_predict, arena_size_bytes
from optimize.prune import (prune_unstructured, strip_pruning, measure_sparsity,
                            prune_structured_cnn1d)

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--ft_epochs", type=int, default=20)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--ratio", type=float, default=0.7)
ap.add_argument("--n_golden", type=int, default=8)
args = ap.parse_args()

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS = cfg["sampling"]["target_hz"]
WIN = int(cfg["window"]["seconds"] * FS)
MARGIN = int(cfg["window"]["label_margin_s"] * FS)
OUT = Path("deploy"); OUT.mkdir(exist_ok=True)
TAG = f"tia{int(round(args.ratio * 10)):02d}"

d = np.load(f"data/processed/sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz",
            allow_pickle=True)
X, y, subject = d["X"], d["y"], d["subject"]

sa = np.array([s.startswith("SA") for s in subject])
val_subs = pick_val_subjects(subject[sa], cfg["split"]["n_val_subjects"],
                             args.seed)
val = np.isin(subject, list(val_subs)) & sa
fit = sa & ~val
MU = X[fit].mean(axis=(0, 1))
SD = X[fit].std(axis=(0, 1)) + 1e-8
Xtr = (X[fit] - MU) / SD
Xva = (X[val] - MU) / SD

# Chuan hoa phai trung voi mo hinh da nap truoc do
meta_b1 = json.loads((OUT / "tang2_b1_meta.json").read_text(encoding="utf-8"))
assert np.allclose(meta_b1["chuan_hoa"]["mean"], MU, atol=1e-6), \
    "Chuan hoa khac voi tang2_b1 — kiem tra lai du lieu"
print(f"Tap huan luyen {fit.sum():,} cua so | kiem dinh {val.sum():,} cua so "
      f"({sorted(val_subs)})")
print("Chuan hoa trung khop voi tang2_b1_meta.json\n")


def to_c_array(blob, name, path_cc, path_h):
    lines = []
    for i in range(0, len(blob), 12):
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in blob[i:i + 12]) + ",")
    path_cc.write_text(
        f'#include "{path_h.name}"\n\n// Kich thuoc: {len(blob):,} byte\n'
        f"alignas(16) const unsigned char {name}[] = {{\n" + "\n".join(lines) +
        f"\n}};\n\nconst unsigned int {name}_len = {len(blob)};\n",
        encoding="utf-8")
    path_h.write_text(f"#pragma once\n\nextern const unsigned char {name}[];\n"
                      f"extern const unsigned int {name}_len;\n", encoding="utf-8")


def io_params(blob):
    it = tf.lite.Interpreter(model_content=blob); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    return {"input_dtype": str(np.dtype(i["dtype"])),
            "input_shape": [int(v) for v in i["shape"]],
            "input_scale": float(i["quantization"][0]),
            "input_zero_point": int(i["quantization"][1]),
            "output_dtype": str(np.dtype(o["dtype"])),
            "output_scale": float(o["quantization"][0]),
            "output_zero_point": int(o["quantization"][1])}


t0 = time.time()

# ---------- 1. Mo hinh goc ----------
print("[1/3] Huan luyen B1 goc ...")
base = compile_and_fit(build_cnn1d((WIN, 3)), Xtr, y[fit], Xva, y[val],
                       epochs=args.epochs, bs=args.bs, seed=args.seed)
print(f"      xong ({time.time()-t0:.0f}s)")

# ---------- 2. Tia khong cau truc ----------
print(f"[2/3] Tia theo phan tu, ti le {args.ratio} ...")
steps = int(np.ceil(fit.sum() / args.bs)) * args.ft_epochs
clone = tf.keras.models.clone_model(base)
clone.set_weights(base.get_weights())          # sao chep TRUOC khi boc
pm = prune_unstructured(clone, args.ratio, 0, steps)
pm.compile(optimizer=tf.keras.optimizers.Adam(5e-4), loss="binary_crossentropy",
           metrics=[tf.keras.metrics.AUC(curve="PR", name="auprc")])
pm.fit(Xtr, y[fit], validation_data=(Xva, y[val]), epochs=args.ft_epochs,
       batch_size=args.bs, class_weight=class_weights(y[fit]),
       callbacks=[tfmot.sparsity.keras.UpdatePruningStep()], verbose=0)
unstr = strip_pruning(pm)
print(f"      xong ({time.time()-t0:.0f}s)")

# ---------- 3. Tia co cau truc ----------
print(f"[3/3] Tia theo bo loc, ti le {args.ratio} ...")
struct, filters = prune_structured_cnn1d(base, (WIN, 3), args.ratio)
struct = compile_and_fit(struct, Xtr, y[fit], Xva, y[val],
                         epochs=args.ft_epochs, bs=args.bs, lr=5e-4,
                         seed=args.seed)
print(f"      xong, so bo loc con lai {filters} ({time.time()-t0:.0f}s)\n")

MODELS = {
    f"{TAG}_khongcautruc": (unstr, "Tia theo phan tu: trong so ve 0 nhung tensor van day."),
    f"{TAG}_cocautruc": (struct, f"Tia theo bo loc: con {filters} bo loc."),
}

golden, rng = [], np.random.default_rng(args.seed)
idx_pos, idx_neg = np.where(y[val] == 1)[0], np.where(y[val] == 0)[0]
k = args.n_golden // 2
sel = np.concatenate([rng.choice(idx_pos, k, replace=False),
                      rng.choice(idx_neg, args.n_golden - k, replace=False)])

print("=" * 72)
for name, (m, role) in MODELS.items():
    blob = convert_int8_full(m, Xtr, y[fit], seed=args.seed)
    iop = io_params(blob)
    p = tflite_predict(blob, Xva)
    wm = window_metrics(y[val], (p >= 0.5).astype(int))
    (OUT / f"{name}.tflite").write_bytes(blob)
    to_c_array(blob, f"g_{name}", OUT / f"{name}_model.cc", OUT / f"{name}_model.h")
    meta = {
        "ten": name, "vai_tro": role,
        "so_tham_so": int(m.count_params()),
        "ti_le_trong_so_bang_0": round(measure_sparsity(m), 4),
        "kich_thuoc_tep_byte": len(blob),
        "kich_thuoc_tep_kb": round(len(blob) / 1024, 2),
        "arena_uoc_luong_kb": round(arena_size_bytes(blob) / 1024, 2),
        "chuan_hoa": {"mean": MU.tolist(), "std": SD.tolist()},
        "luong_tu_hoa": iop, "nguong_goi_y": 0.5,
        "kiem_tra_tren_tap_kiem_dinh": {
            "sensitivity": round(wm["sensitivity"], 4),
            "specificity": round(wm["specificity"], 4),
            "precision": round(wm["precision"], 4)},
        "canh_bao": "Huan luyen tren TOAN BO nhom SA de trien khai; "
                    "chi so chat luong lay tu LOSO (chuong 4).",
    }
    (OUT / f"{name}_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{name}")
    print(f"  tham so {meta['so_tham_so']:,} | trong so bang 0 "
          f"{meta['ti_le_trong_so_bang_0']*100:.1f} % | tep {meta['kich_thuoc_tep_kb']} KB"
          f" | arena uoc luong {meta['arena_uoc_luong_kb']} KB")
    print(f"  kiem tra nhanh: sens {wm['sensitivity']:.3f} spec {wm['specificity']:.3f}")
    for j, i in enumerate(sel):
        xq = np.clip(np.round(Xva[i] / iop["input_scale"]) + iop["input_zero_point"],
                     -128, 127).astype(np.int8)
        golden.append((name, j, int(y[val][i]), float(p[i]), xq.flatten().tolist()))

lines = ["#pragma once", "", "// Vector kiem chung cho cac mo hinh da tia.", ""]
for name, j, lab, exp, arr in golden:
    vn = f"g_golden_{name}_{j}"
    lines += [f"// {name} #{j} | nhan that = {lab} | dau ra mong doi = {exp:.6f}",
              f"const signed char {vn}[] = {{{', '.join(map(str, arr))}}};",
              f"const float {vn}_expected = {exp:.6f}f;", ""]
(OUT / "golden_vectors_tia.h").write_text("\n".join(lines), encoding="utf-8")
print("=" * 72)
print(f"Da sinh deploy/golden_vectors_tia.h ({len(golden)} vector)")
print(f"Tong thoi gian {time.time()-t0:.0f}s")
