"""Non-operational diagnostic: CNN-LSTM that also reads observed rainfall after the issue day (validation only).

The window is extended from 8 to 8 + h steps. Steps t+1..t+h hold only the two rainfall channels and a
future-step flag; every other channel is zero there. Training follows the final CNN-LSTM (selected
configuration, Adam/MSE, early stopping on validation loss with patience 50, at most 300 epochs, 8 seeds).
"""
import argparse
import json
import os
import subprocess
import sys
from time import perf_counter

import numpy as np

from .data import MODELS, RESULTS, ROOT
from .features import CHANNELS
from .search import CACHE
from .training import HORIZONS, SEEDS, load_splits, save_archive, to_discharge

MODEL = "CNN-LSTM"
RAIN_CHANNELS = ("rainfall_morning", "rainfall_same_day")
RAIN_INDEX = [CHANNELS.index(channel) for channel in RAIN_CHANNELS]
N_CHANNELS = len(CHANNELS) + 1  # plus the future-step flag
STEM = "cnn-lstm_future_rain"


def daily_rainfall(splits):
    """Daily rainfall fields (17 gauges x 2 channels) collected from all input windows of the given splits."""
    rain = {}
    for split in splits:
        for days, window in zip(split.inputs, split.x[..., RAIN_INDEX]):
            for day, field in zip(days, window):
                previous = rain.setdefault(day, field)
                if not np.array_equal(previous, field):
                    raise ValueError(f"Rainfall of {day} differs between windows")
    return rain


def future_rainfall(split, horizon, rain):
    """Observed rainfall of days t+1..t+h for each sample (issue day t = target - h); NaN where unavailable."""
    issue = split.dates - np.timedelta64(horizon, "D")
    out = np.full((len(split.dates), horizon, 17, len(RAIN_CHANNELS)), np.nan, dtype=np.float32)
    for i, day in enumerate(issue):
        for k in range(1, horizon + 1):
            field = rain.get(day + np.timedelta64(k, "D"))
            if field is not None:
                out[i, k - 1] = field
    return out


def diagnostic_inputs(split, horizon, rain):
    """Return the (samples, 8 + h, 17, 14) tensor and a mask of samples with complete future rainfall."""
    future = future_rainfall(split, horizon, rain)
    complete = ~np.isnan(future).any(axis=(1, 2, 3))
    x = np.zeros((len(split.x), 8 + horizon, 17, N_CHANNELS), dtype=np.float32)
    x[:, :8, :, :-1] = split.x
    x[:, 8:, :, RAIN_INDEX] = np.nan_to_num(future)
    x[:, 8:, :, -1] = 1.0
    return x, complete


def paths(horizon, seed):
    name = f"{STEM}_h{horizon}_s{seed}"
    return CACHE / "diagnostic" / f"{name}.npz", MODELS / "diagnostic" / f"{name}.weights.h5"


def train(horizon, seed, epochs=300, *, require_gpu=False, output=None, weights=None):
    import tensorflow as tf

    from .models import build_model

    devices = tf.config.list_physical_devices("GPU")
    if require_gpu and not devices:
        raise RuntimeError("TensorFlow cannot see a GPU")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    start = perf_counter()
    rain = daily_rainfall(load_splits(1))
    training, validation = load_splits(horizon)
    x_train, complete_train = diagnostic_inputs(training, horizon, rain)
    x_val, complete_val = diagnostic_inputs(validation, horizon, rain)
    assert complete_train.all(), "Training samples without future rainfall"
    config = json.loads((RESULTS / "selected_configurations.json").read_text())[MODEL]["config"]
    model = build_model(MODEL, config, steps=8 + horizon, channels=N_CHANNELS)
    history = model.fit(
        x_train, training.y, validation_data=(x_val[complete_val], validation.y[complete_val]),
        epochs=epochs, batch_size=config["batch"],
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=50, restore_best_weights=True)],
        verbose=0,
    )
    point = to_discharge(model.predict(x_val[complete_val], batch_size=config["batch"], verbose=0).ravel())
    assert np.isfinite(point).all()
    if weights is not None:
        weights.parent.mkdir(parents=True, exist_ok=True)
        temp = weights.with_suffix(".tmp.weights.h5")
        model.save_weights(temp)
        temp.replace(weights)
    data = {"point": point, "dates": validation.dates[complete_val],
            "loss": np.asarray(history.history["loss"]), "val_loss": np.asarray(history.history["val_loss"]),
            "epochs": len(history.history["loss"]), "best_epoch": np.argmin(history.history["val_loss"]) + 1,
            "seconds": perf_counter() - start}
    if output is not None:
        save_archive(output, **data)
    return {key: float(data[key]) for key in ("epochs", "best_epoch", "seconds")}


def run_worker(horizon, seed):
    output, weights = paths(horizon, seed)
    if output.is_file() and weights.is_file():
        return output
    env = os.environ.copy()
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    args = [sys.executable, "-m", "src.diagnostics", str(horizon), str(seed), "--require-gpu",
            "--output", str(output), "--weights", str(weights)]
    print(f"Training diagnostic {MODEL}, h{horizon}, seed {seed}", flush=True)
    subprocess.run(args, cwd=ROOT, env=env, check=True)
    return output


def run_diagnostic():
    return [run_worker(horizon, seed) for horizon in HORIZONS for seed in SEEDS]


def missing_runs():
    return [(horizon, seed) for horizon in HORIZONS for seed in SEEDS
            if not all(path.is_file() for path in paths(horizon, seed))]


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("horizon", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    print(json.dumps(train(args.horizon, args.seed, args.epochs, require_gpu=args.require_gpu,
                           output=args.output, weights=args.weights)), flush=True)


if __name__ == "__main__":
    main()
