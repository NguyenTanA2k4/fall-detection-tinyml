"""Ham ho tro huan luyen."""
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight


def normalize(Xtr, Xte_list):
    """Chuan hoa theo thong ke cua RIENG tap huan luyen."""
    mu = Xtr.mean(axis=(0, 1), keepdims=True)
    sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-8
    return ((Xtr - mu) / sd,
            [(X - mu) / sd for X in Xte_list],
            {"mean": mu.squeeze().tolist(), "std": sd.squeeze().tolist()})


def class_weights(y):
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    return {0: float(w[0]), 1: float(w[1])}


def compile_and_fit(model, Xtr, ytr, Xva, yva, epochs=60, bs=64, lr=1e-3,
                    seed=42, verbose=0):
    tf.keras.utils.set_random_seed(seed)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="auprc")],
    )
    cb = [
        tf.keras.callbacks.EarlyStopping(monitor="val_auprc", mode="max",
                                         patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auprc", mode="max",
                                             factor=0.5, patience=5, min_lr=1e-5),
    ]
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs,
              batch_size=bs, class_weight=class_weights(ytr),
              callbacks=cb, verbose=verbose)
    return model


def pick_threshold(y_val, p_val, min_sens=0.95):
    """Nguong cao nhat van dat do nhay toi thieu. Chon tren VALIDATION."""
    best, n_pos = 0.5, max(int((y_val == 1).sum()), 1)
    for thr in np.linspace(0.01, 0.99, 99):
        sens = ((p_val >= thr) & (y_val == 1)).sum() / n_pos
        if sens >= min_sens:
            best = thr
    return float(best)