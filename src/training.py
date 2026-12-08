"""Validation-only tensor loader and isolated neural training worker."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import PROCESSED, TARGET, TRAIN, VALIDATION
from .features import CHANNELS
from .metrics import evaluate

HORIZONS = (1, 2, 3)
SEEDS = tuple(range(8))


@dataclass(frozen=True)
class Split:
    x: np.ndarray
    y: np.ndarray
    dates: np.ndarray
    inputs: np.ndarray
    sites: tuple[str, ...]
    channels: tuple[str, ...]


def load_splits(horizon):
    if horizon not in HORIZONS:
        raise ValueError(f"Unsupported horizon: {horizon}")
    splits = []
    for name, period in (("train", TRAIN), ("val", VALIDATION)):
        with np.load(PROCESSED / f"{name}_h{horizon}.npz", allow_pickle=False) as archive:
            dates, inputs = archive["target_dates"], archive["input_dates"]
            cutoff = VALIDATION[-1].to_datetime64()
            assert (dates <= cutoff).all() and (inputs <= cutoff).all(), "Held-out date loaded"
            expected = period.to_numpy()[7 + horizon:] if name == "train" else period.to_numpy()
            np.testing.assert_array_equal(dates, expected)
            np.testing.assert_array_equal(
                inputs, dates[:, None] - (horizon + np.arange(7, -1, -1)).astype("timedelta64[D]")
            )
            x, y = archive["X"], archive["y"]
            sites, channels = tuple(archive["sites"]), tuple(archive["channels"])
            assert x.shape == (len(dates), 8, 17, 13) and y.shape == (len(dates),)
            assert len(sites) == len(set(sites)) == 17 and TARGET in sites and channels == CHANNELS
            splits.append(Split(x, y, dates, inputs, sites, channels))
    assert splits[0].sites == splits[1].sites
    return tuple(splits)


def to_discharge(values):
    scale = json.loads((PROCESSED / "metadata.json").read_text())["scaling"]["discharge"]
    return np.asarray(values, dtype=np.float64) * scale["std"][TARGET] + scale["mean"][TARGET]


def save_archive(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **data)
    temp.replace(path)


def train(name, config, horizon, seed, epochs=300, *, final=False, require_gpu=False,
          output=None, weights=None):
    import tensorflow as tf

    from .models import MC_MODELS, build_model, model_inputs
    from .uncertainty import predictive_draws

    devices = tf.config.list_physical_devices("GPU")
    if require_gpu and not devices:
        raise RuntimeError("TensorFlow cannot see a GPU")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    start = perf_counter()
    training, validation = load_splits(horizon)
    x_train, x_val = model_inputs(name, training), model_inputs(name, validation)
    model = build_model(name, config)
    history = model.fit(
        x_train, training.y, validation_data=(x_val, validation.y),
        epochs=epochs, batch_size=config["batch"],
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=50,
                                                    restore_best_weights=True)],
        verbose=0,
    )
    point = to_discharge(model.predict(x_val, batch_size=config["batch"], verbose=0).ravel())
    assert np.isfinite(point).all()
    data = {"point": point, "epochs": len(history.history["loss"]),
            "best_epoch": np.argmin(history.history["val_loss"]) + 1}
    if final:
        data.update(loss=np.asarray(history.history["loss"]), val_loss=np.asarray(history.history["val_loss"]))
    if final and name in MC_MODELS:
        prediction = model.predict(x_train, batch_size=config["batch"], verbose=0).ravel()
        variance = np.var(training.y.astype(np.float64) - prediction, ddof=0)
        draws = predictive_draws(model, x_val, variance, seed)
        lower, upper = np.percentile(to_discharge(draws), (2.5, 97.5), axis=0)
        data.update(draws=draws, variance=variance, lower=lower, upper=upper)
    if weights is not None:
        weights.parent.mkdir(parents=True, exist_ok=True)
        temp = weights.with_suffix(".tmp.weights.h5")
        model.save_weights(temp)
        temp.replace(weights)
    data["seconds"] = perf_counter() - start
    if output is not None:
        save_archive(output, **data)
    scores = evaluate(to_discharge(validation.y), point)
    return {**scores, **{key: float(data[key]) for key in ("epochs", "best_epoch", "seconds")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("config", type=json.loads)
    parser.add_argument("horizon", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    print(json.dumps(train(args.model, args.config, args.horizon, args.seed, args.epochs,
                           final=args.final, require_gpu=args.require_gpu,
                           output=args.output, weights=args.weights)), flush=True)


if __name__ == "__main__":
    main()
