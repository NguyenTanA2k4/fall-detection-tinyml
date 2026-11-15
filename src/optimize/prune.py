"""Tia mo hinh: theo phan tu (khong cau truc) va theo bo loc (co cau truc)."""
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from tensorflow.keras import layers, Model


# ---------- Tia khong cau truc ----------

def prune_unstructured(model, target_sparsity=0.5, begin_step=0,
                       end_step=1000):
    """
    Dua mot ti le trong so ve 0 nhung GIU NGUYEN hinh dang tensor.
    Day la bien the doi chung cho gia thuyet H3.
    """
    sched = tfmot.sparsity.keras.PolynomialDecay(
        initial_sparsity=0.0, final_sparsity=target_sparsity,
        begin_step=begin_step, end_step=end_step)
    return tfmot.sparsity.keras.prune_low_magnitude(
        model, pruning_schedule=sched)


def strip_pruning(model):
    return tfmot.sparsity.keras.strip_pruning(model)


def measure_sparsity(model):
    """Ti le trong so bang 0 trong cac lop tich chap va day du."""
    zeros = total = 0
    for w in model.trainable_weights:
        a = w.numpy()
        if a.ndim < 2:
            continue
        zeros += int((a == 0).sum())
        total += a.size
    return zeros / max(total, 1)


# ---------- Tia co cau truc ----------

def filter_l1_norm(conv_layer):
    """Chuan L1 cua tung bo loc. Kernel Conv1D co dang (k, in_ch, out_ch)."""
    W = conv_layer.get_weights()[0]
    return np.abs(W).sum(axis=tuple(range(W.ndim - 1)))


def keep_indices(conv_layer, ratio):
    """Chon chi so bo loc duoc giu lai, theo chuan L1."""
    imp = filter_l1_norm(conv_layer)
    k = max(1, int(round(len(imp) * (1 - ratio))))
    return np.sort(np.argsort(imp)[-k:])


def build_cnn1d_custom(input_shape, n_filters, kernel=5, dense=32):
    """Dung lai kien truc B1 voi so kenh tuy y."""
    inp = layers.Input(shape=input_shape)
    x = inp
    for f in n_filters:
        x = layers.Conv1D(f, kernel, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling1D(2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(dense, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return Model(inp, out, name="B1_pruned")


def prune_structured_cnn1d(model, input_shape, ratio=0.5, dense=32):
    """
    Tia THAT SU: chon bo loc quan trong, dung lai mo hinh nho hon,
    roi sao chep trong so cua cac bo loc duoc giu.
    Chi ap dung cho kien truc B1 (Conv1D + BN + ReLU + Pool).
    """
    convs = [l for l in model.layers if isinstance(l, layers.Conv1D)]
    bns = [l for l in model.layers if isinstance(l, layers.BatchNormalization)]

    keeps = [keep_indices(c, ratio) for c in convs]
    new_filters = [len(k) for k in keeps]
    new = build_cnn1d_custom(input_shape, new_filters, dense=dense)

    new_convs = [l for l in new.layers if isinstance(l, layers.Conv1D)]
    new_bns = [l for l in new.layers if isinstance(l, layers.BatchNormalization)]

    prev_keep = None
    for i, (c_old, c_new, k) in enumerate(zip(convs, new_convs, keeps)):
        W = c_old.get_weights()[0]              # (kernel, in_ch, out_ch)
        if prev_keep is not None:
            W = W[:, prev_keep, :]
        W = W[:, :, k]
        c_new.set_weights([W])

        g, b, mm, mv = bns[i].get_weights()
        new_bns[i].set_weights([g[k], b[k], mm[k], mv[k]])
        prev_keep = k

    # Lop Dense sau GlobalAveragePooling: cat theo kenh con lai
    d_old = [l for l in model.layers if isinstance(l, layers.Dense)]
    d_new = [l for l in new.layers if isinstance(l, layers.Dense)]
    Wd, bd = d_old[0].get_weights()
    d_new[0].set_weights([Wd[prev_keep, :], bd])
    d_new[1].set_weights(d_old[1].get_weights())

    return new, new_filters