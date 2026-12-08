"""Neural architectures for direct, single-horizon discharge prediction."""
import numpy as np

from .data import TARGET
from .features import STATIC_CHANNELS

MODELS = ("CNN-LSTM", "LSTM", "CNN", "Temporal LSTM")
MC_MODELS = ("CNN-LSTM", "LSTM")
CONV_MODELS = ("CNN-LSTM", "CNN")


def model_inputs(name, split):
    if name != "Temporal LSTM":
        return split.x
    channels = split.channels
    local_indices = [channels.index(key) for key in
                     ("discharge", "discharge_fill_flag", *STATIC_CHANNELS)]
    basin_indices = [channels.index(key) for key in
                     ("rainfall_morning", "rainfall_same_day", "tmax", "tmin",
                      "soil_moisture_0_10cm", "soil_moisture_0_100cm")]
    outlet = np.take(split.x[:, :, split.sites.index(TARGET), :], local_indices, axis=-1)
    basin = np.take(split.x, basin_indices, axis=-1).mean(axis=2)
    return np.concatenate((outlet, basin), axis=-1)


def build_model(name, config, steps=8, channels=13):
    from tensorflow import keras

    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")
    layers = keras.layers
    units = config["units"]
    dropout = config["dropout"]
    if (steps, channels) != (8, 13) and name not in ("CNN-LSTM", "LSTM"):
        raise ValueError("Only CNN-LSTM and LSTM accept other window shapes")
    inputs = keras.Input((8, 13) if name == "Temporal LSTM" else (steps, 17, channels))
    x = inputs
    if name in CONV_MODELS:
        filters = config["filters"]
        convolution = layers.Conv2D(filters, (1, 3), padding="valid", activation="relu",
                                    kernel_initializer="he_normal")
        if name == "CNN-LSTM":
            x = layers.TimeDistributed(convolution)(layers.Reshape((steps, 1, 17, channels))(x))
            x = layers.Reshape((steps, 15 * filters))(layers.Dropout(dropout)(x))
        else:
            x = layers.Flatten()(convolution(x))
            x = layers.Dense(units, activation="tanh", kernel_initializer="glorot_uniform")(x)
            x = layers.Dropout(dropout)(x)
    elif name == "LSTM":
        x = layers.Reshape((steps, 17 * channels))(x)
    if name != "CNN":
        x = layers.LSTM(units, return_sequences=True)(x)
        x = layers.Dropout(dropout)(x)
        x = layers.LSTM(units)(x)
        x = layers.Dropout(dropout)(x)
    model = keras.Model(inputs, layers.Dense(1)(x))
    model.compile(optimizer=keras.optimizers.Adam(config["learning_rate"]), loss="mse")
    return model
