"""
Kiem tra lai so phep nhan cong (MAC) cua ba mo hinh trien khai.

Chay trong thu muc goc du an:
    python check_macs.py

Ket qua mong doi (tinh tay tu cau truc mo hinh):
    tang loc DS-CNN nho : cu 12,016  -> dung 28,816
    B2                  : cu 24,032  -> dung 83,232
    B1                  : cu 1,074,080 -> dung 1,074,080 (khong doi)
"""
import sys
from pathlib import Path

import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent / "src"))
from models.cnn import build_cnn1d, build_ds_cnn


def macs_cu(model):
    """Ban cu trong run_cascade.py / run_cascade_v2.py."""
    total = 0
    for l in model.layers:
        if isinstance(l, tf.keras.layers.Conv1D):
            k = l.kernel_size[0]
            out_len, out_ch = l.output_shape[1], l.output_shape[2]
            in_ch = l.input_shape[2]
            if isinstance(l, tf.keras.layers.SeparableConv1D):
                total += out_len * (k * in_ch + in_ch * out_ch)
            else:
                total += out_len * k * in_ch * out_ch
        elif isinstance(l, tf.keras.layers.Dense):
            total += l.input_shape[-1] * l.units
    return total


def macs_dung(model):
    """Kiem tra SeparableConv1D TRUOC Conv1D."""
    total = 0
    for l in model.layers:
        if isinstance(l, tf.keras.layers.SeparableConv1D):
            k = l.kernel_size[0]
            out_len, out_ch = l.output_shape[1], l.output_shape[2]
            in_ch = l.input_shape[2]
            dm = l.depth_multiplier
            total += out_len * (k * in_ch * dm + in_ch * dm * out_ch)
        elif isinstance(l, tf.keras.layers.Conv1D):
            k = l.kernel_size[0]
            out_len, out_ch = l.output_shape[1], l.output_shape[2]
            in_ch = l.input_shape[2]
            total += out_len * k * in_ch * out_ch
        elif isinstance(l, tf.keras.layers.Dense):
            total += l.input_shape[-1] * l.units
    return total


shape = (100, 3)
models = {
    "tang loc DS-CNN nho": build_ds_cnn(shape, n_filters=(8, 16, 16)),
    "B2": build_ds_cnn(shape, n_filters=(16, 32, 32)),
    "B1": build_cnn1d(shape),
}

sep = [l for l in models["B2"].layers if isinstance(l, tf.keras.layers.SeparableConv1D)]
print("SeparableConv1D co phai la Conv1D khong?",
      isinstance(sep[0], tf.keras.layers.Conv1D) if sep else "khong co lop tach kenh")
print()
print(f"{'Mo hinh':22s} {'tham so':>9s} {'MAC cu':>12s} {'MAC dung':>12s}")
for name, m in models.items():
    print(f"{name:22s} {m.count_params():9,d} {macs_cu(m):12,d} {macs_dung(m):12,d}")
