"""
Xuat cac mo hinh can thiet de nap len ESP32-S3.

Khac voi cac script danh gia truoc do, o day KHONG giu lai doi tuong nao
de kiem tra: toan bo 23 doi tuong nhom SA duoc dung de huan luyen, tru mot
so it doi tuong tach ra lam tap kiem dinh cho viec dung som. Ly do la
buoc nay nham TRIEN KHAI, khong nham danh gia — danh gia da thuc hien
xong bang giao thuc LOSO o cac muc truoc.

Moi mo hinh sinh ra 4 tep trong thu muc deploy/:
    <ten>.tflite        mo hinh da luong tu hoa INT8 toan phan
    <ten>_model.cc      mang C de nhung vao firmware
    <ten>_model.h       khai bao tuong ung
    <ten>_meta.json     sieu du lieu: chuan hoa, tham so luong tu hoa, nguong

Ngoai ra sinh mot tep dung chung:
    deploy/golden_vectors.h   vector kiem chung dau vao va dau ra mong doi

Cach chay:
    python export_models.py
    python export_models.py --only tang1_dscnn_nho
"""
import sys, json, time, argparse
from pathlib import Path

import numpy as np
import yaml
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data.splits import pick_val_subjects
from models.cnn import build_cnn1d, build_ds_cnn
from train_utils import compile_and_fit
from metrics import window_metrics
from optimize.quantize import convert_int8_full, tflite_predict, arena_size_bytes

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--n_golden", type=int, default=8,
                help="so vector kiem chung xuat ra")
ap.add_argument("--only", default=None, help="chi xuat mot mo hinh")
args = ap.parse_args()

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
FS = cfg["sampling"]["target_hz"]
WIN = int(cfg["window"]["seconds"] * FS)
MARGIN = int(cfg["window"]["label_margin_s"] * FS)

OUT = Path("deploy"); OUT.mkdir(exist_ok=True)

d = np.load(f"data/processed/sisfall_{FS}hz_w{WIN}_m{MARGIN}.npz",
            allow_pickle=True)
X, y, subject = d["X"], d["y"], d["subject"]

# ---------- Tap huan luyen: toan bo nhom SA ----------
sa = np.array([s.startswith("SA") for s in subject])
val_subs = pick_val_subjects(subject[sa], cfg["split"]["n_val_subjects"],
                             args.seed)
val = np.isin(subject, list(val_subs)) & sa
fit = sa & ~val

# Chuan hoa tinh tren tap huan luyen, PHAI luu lai de dung tren thiet bi
MU = X[fit].mean(axis=(0, 1))
SD = X[fit].std(axis=(0, 1)) + 1e-8
Xtr = (X[fit] - MU) / SD
Xva = (X[val] - MU) / SD

print(f"Tap huan luyen: {fit.sum():,} cua so, {int(y[fit].sum()):,} duong")
print(f"Tap kiem dinh : {val.sum():,} cua so, {int(y[val].sum()):,} duong "
      f"(doi tuong {sorted(val_subs)})")
print(f"Chuan hoa: mean = {MU.round(4).tolist()}, std = {SD.round(4).tolist()}\n")

# ---------- Danh sach mo hinh can xuat ----------
MODELS = {
    "tang1_dscnn_nho": {
        "build": lambda: build_ds_cnn((WIN, 3), n_filters=(8, 16, 16)),
        "vai_tro": "Tang loc cua kien truc phan tang. Chay tren MOI cua so.",
        "nguong_goi_y": 0.357,
    },
    "tang2_b1": {
        "build": lambda: build_cnn1d((WIN, 3)),
        "vai_tro": "Tang phan loai. Chi chay khi tang 1 bao hieu.",
        "nguong_goi_y": 0.5,
    },
    "b2_doclap": {
        "build": lambda: build_ds_cnn((WIN, 3), n_filters=(16, 32, 32)),
        "vai_tro": "Mo hinh doc lap de doi chieu, khong dung phan tang.",
        "nguong_goi_y": 0.5,
    },
}
if args.only:
    MODELS = {args.only: MODELS[args.only]}


def to_c_array(blob, name, path_cc, path_h):
    """Sinh mang C. Khong dung xxd vi Windows khong co san."""
    lines = []
    for i in range(0, len(blob), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in blob[i:i + 12])
        lines.append("  " + chunk + ",")
    body = "\n".join(lines)

    cc = (f'#include "{path_h.name}"\n\n'
          f"// Kich thuoc: {len(blob):,} byte\n"
          f"alignas(16) const unsigned char {name}[] = {{\n{body}\n}};\n\n"
          f"const unsigned int {name}_len = {len(blob)};\n")
    h = (f"#pragma once\n\n"
         f"extern const unsigned char {name}[];\n"
         f"extern const unsigned int {name}_len;\n")
    path_cc.write_text(cc, encoding="utf-8")
    path_h.write_text(h, encoding="utf-8")


def tflite_io_params(blob):
    interp = tf.lite.Interpreter(model_content=blob)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    return {
        "input_dtype": str(np.dtype(inp["dtype"])),
        "input_shape": [int(v) for v in inp["shape"]],
        "input_scale": float(inp["quantization"][0]),
        "input_zero_point": int(inp["quantization"][1]),
        "output_dtype": str(np.dtype(out["dtype"])),
        "output_scale": float(out["quantization"][0]),
        "output_zero_point": int(out["quantization"][1]),
    }


golden_rows, t0 = [], time.time()

for name, spec in MODELS.items():
    print("=" * 70)
    print(f"XUAT: {name}")
    print("=" * 70)

    model = spec["build"]()
    n_par = model.count_params()
    model = compile_and_fit(model, Xtr, y[fit], Xva, y[val],
                            epochs=args.epochs, bs=args.bs, seed=args.seed)

    blob = convert_int8_full(model, Xtr, y[fit], seed=args.seed)
    io_p = tflite_io_params(blob)
    arena = arena_size_bytes(blob) / 1024

    # kiem tra nhanh tren tap kiem dinh
    p = tflite_predict(blob, Xva)
    thr = spec["nguong_goi_y"]
    wm = window_metrics(y[val], (p >= thr).astype(int))

    (OUT / f"{name}.tflite").write_bytes(blob)
    to_c_array(blob, f"g_{name}",
               OUT / f"{name}_model.cc", OUT / f"{name}_model.h")

    meta = {
        "ten": name,
        "vai_tro": spec["vai_tro"],
        "so_tham_so": int(n_par),
        "kich_thuoc_tep_byte": len(blob),
        "kich_thuoc_tep_kb": round(len(blob) / 1024, 2),
        "arena_uoc_luong_kb": round(arena, 2),
        "cua_so": {"so_mau": WIN, "so_kenh": 3,
                   "tan_so_hz": FS,
                   "do_dai_giay": cfg["window"]["seconds"],
                   "buoc_nhay_giay": cfg["window"]["seconds"] *
                                     (1 - cfg["window"]["overlap"])},
        "chuan_hoa": {"mean": MU.tolist(), "std": SD.tolist(),
                      "ghi_chu": "x_chuan = (x_g - mean) / std, tinh theo tung truc"},
        "luong_tu_hoa": io_p,
        "nguong_goi_y": thr,
        "kiem_tra_tren_tap_kiem_dinh": {
            "sensitivity": round(wm["sensitivity"], 4),
            "specificity": round(wm["specificity"], 4),
            "precision": round(wm["precision"], 4),
        },
        "canh_bao": ("Tep nay huan luyen tren TOAN BO nhom SA nen chi so o tren "
                     "KHONG phai ket qua danh gia. Ket qua danh gia lay tu "
                     "giao thuc LOSO trong chuong 4."),
    }
    (OUT / f"{name}_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"  Tham so       : {n_par:,}")
    print(f"  Kich thuoc tep: {len(blob)/1024:.2f} KB")
    print(f"  Arena uoc luong: {arena:.2f} KB")
    print(f"  Dau vao : {io_p['input_dtype']} {io_p['input_shape']} | "
          f"scale={io_p['input_scale']:.8f} zp={io_p['input_zero_point']}")
    print(f"  Dau ra  : {io_p['output_dtype']} | "
          f"scale={io_p['output_scale']:.8f} zp={io_p['output_zero_point']}")
    print(f"  Kiem tra: sens {wm['sensitivity']:.3f} spec {wm['specificity']:.3f}")

    # ---------- vector kiem chung ----------
    rng = np.random.default_rng(args.seed)
    idx_pos = np.where(y[val] == 1)[0]
    idx_neg = np.where(y[val] == 0)[0]
    k = args.n_golden // 2
    sel = np.concatenate([rng.choice(idx_pos, k, replace=False),
                          rng.choice(idx_neg, args.n_golden - k, replace=False)])
    for j, i in enumerate(sel):
        xq = np.clip(np.round(Xva[i] / io_p["input_scale"])
                     + io_p["input_zero_point"], -128, 127).astype(np.int8)
        golden_rows.append({
            "model": name, "idx": j,
            "label": int(y[val][i]),
            "expected": float(p[i]),
            "input_int8": xq.flatten().tolist(),
        })

    tf.keras.backend.clear_session()
    print()

# ---------- Sinh tep vector kiem chung ----------
if golden_rows:
    lines = ["#pragma once", "",
             "// Vector kiem chung: nap tung vector vao mo hinh tren thiet bi",
             "// va so dau ra voi gia tri mong doi. Chenh lech phai o muc lam tron.",
             "// Neu lech nhieu, nguyen nhan thuong la sai buoc luong tu hoa dau vao.",
             ""]
    for r in golden_rows:
        arr = ", ".join(str(v) for v in r["input_int8"])
        vn = f"g_golden_{r['model']}_{r['idx']}"
        lines.append(f"// {r['model']} #{r['idx']} | nhan that = {r['label']} "
                     f"| dau ra mong doi = {r['expected']:.6f}")
        lines.append(f"const signed char {vn}[] = {{{arr}}};")
        lines.append(f"const float {vn}_expected = {r['expected']:.6f}f;")
        lines.append("")
    (OUT / "golden_vectors.h").write_text("\n".join(lines), encoding="utf-8")
    print(f"Da sinh deploy/golden_vectors.h voi {len(golden_rows)} vector")

print(f"\nToan bo tep nam trong thu muc deploy/  ({time.time()-t0:.0f}s)")
print("\nDANH SACH TEP:")
for f in sorted(OUT.iterdir()):
    print(f"  {f.name:34s} {f.stat().st_size/1024:8.1f} KB")