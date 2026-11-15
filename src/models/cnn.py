"""Kien truc mo hinh baseline."""
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_cnn1d(input_shape, n_filters=(32, 64, 64), kernel=5, dense=32):
    """B1: CNN 1D thong thuong, float32."""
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
    return Model(inp, out, name="B1_cnn1d")


def build_ds_cnn(input_shape, n_filters=(16, 32, 32), kernel=5):
    """B2: CNN tach kenh theo chieu sau, float32."""
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(n_filters[0], kernel, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(2)(x)
    for f in n_filters[1:]:
        x = layers.SeparableConv1D(f, kernel, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling1D(2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return Model(inp, out, name="B2_ds_cnn")