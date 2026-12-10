import os

os.environ["KERAS_BACKEND"] = "mlx"

import keras
import keras_hub
import keras_mlx
import mlx.core as mx

assert keras.backend.backend() == "mlx"
assert mx.default_device() == mx.gpu, mx.default_device()
print(keras.__version__, keras_hub.__version__, keras_mlx.__version__, mx.__version__, mx.default_device())

causal_lm = keras_hub.models.CausalLM.from_preset("gpt2_base_en")
text = causal_lm.generate("The quick brown fox", max_length=30)
print(repr(text))
assert text.startswith("The quick brown fox") and len(text) > len("The quick brown fox")
