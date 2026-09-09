import tensorflow as tf, numpy as np, scipy, sklearn
import keras
import tensorflow_model_optimization as tfmot

print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("NumPy:", np.__version__)
print("SciPy:", scipy.__version__)
print("scikit-learn:", sklearn.__version__)
print("tfmot:", tfmot.__version__)

m = tf.keras.Sequential([tf.keras.layers.Dense(4, input_shape=(8,))])
q = tfmot.quantization.keras.quantize_model(m)
print("QAT: OK")