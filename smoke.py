import os
import tempfile

import mlx.core as mx
import numpy as np

import keras
import keras_mlx

assert keras.backend.backend() == "mlx"
assert mx.default_device() == mx.gpu, mx.default_device()
print(keras.__version__, keras_mlx.__version__, mx.__version__)

rng = np.random.default_rng(0)
x = rng.normal(size=(512, 16)).astype("float32")
y = (x.sum(axis=1) > 0).astype("int32")
model = keras.Sequential(
    [
        keras.Input((16,)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(2),
    ]
)
model.compile(
    "adam",
    keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
history = model.fit(x, y, epochs=5, batch_size=32, verbose=0)
print("loss", history.history["loss"])
assert history.history["loss"][-1] < history.history["loss"][0]
before = model.predict(x, verbose=0)
path = os.path.join(tempfile.mkdtemp(), "model.keras")
model.save(path)
after = keras.saving.load_model(path).predict(x, verbose=0)
assert np.abs(after - before).max() == 0
