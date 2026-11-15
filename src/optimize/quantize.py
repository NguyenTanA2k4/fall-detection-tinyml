"""Luong tu hoa mo hinh sang INT8 va do dung luong that."""
import numpy as np
import tensorflow as tf


def representative_dataset_gen(X_train, y_train, n=300, seed=42):
    """
    Tap dai dien phai lay tu TAP HUAN LUYEN va co CA HAI LOP.
    Neu chi lay mau am, dai luong tu hoa khong bao phu vung gia toc cao
    cua cu nga, khien do nhay tut manh.
    """
    rng = np.random.default_rng(seed)
    idx_pos = np.where(y_train == 1)[0]
    idx_neg = np.where(y_train == 0)[0]
    n_pos = min(len(idx_pos), n // 2)
    n_neg = min(len(idx_neg), n - n_pos)
    idx = np.concatenate([
        rng.choice(idx_pos, n_pos, replace=False),
        rng.choice(idx_neg, n_neg, replace=False),
    ])
    rng.shuffle(idx)

    def gen():
        for i in idx:
            yield [X_train[i:i + 1].astype(np.float32)]
    return gen


def convert_fp32(model):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    return conv.convert()


def convert_dynamic(model):
    """Luong tu hoa trong so sang int8, kich hoat van la float."""
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    return conv.convert()


def convert_int8_full(model, X_train, y_train, n_rep=300, seed=42):
    """Luong tu hoa toan phan: trong so, kich hoat, dau vao va dau ra deu int8."""
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative_dataset_gen(
        X_train, y_train, n_rep, seed)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def tflite_predict(tflite_bytes, X, batch_log=None):
    """Chay suy luan bang interpreter TFLite, tra ve xac suat."""
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    is_int8 = inp["dtype"] == np.int8
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]

    preds = np.empty(len(X), dtype=np.float32)
    for i in range(len(X)):
        x = X[i:i + 1].astype(np.float32)
        if is_int8:
            x = np.clip(np.round(x / in_scale) + in_zp, -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        o = interp.get_tensor(out["index"])[0][0]
        if out["dtype"] == np.int8:
            o = (float(o) - out_zp) * out_scale
        preds[i] = o
    return preds


def arena_size_bytes(tflite_bytes):
    """Uoc luong vung nho tensor ma interpreter can cap phat."""
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    total = 0
    for d in interp.get_tensor_details():
        shape = d.get("shape")
        if shape is None or len(shape) == 0:
            continue
        n = int(np.prod(shape))
        itemsize = np.dtype(d["dtype"]).itemsize
        total += n * itemsize
    return total