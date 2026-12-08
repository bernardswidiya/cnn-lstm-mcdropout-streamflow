"""Fixed-parameter ARIMA and daily validation products."""
from itertools import product
import json
from time import perf_counter

import numpy as np
import pandas as pd

from .data import TARGET, TRAIN, VALIDATION
from .metrics import INTERVAL_METRICS, POINT_METRICS, evaluate
from .models import MC_MODELS, MODELS
from .search import RESULTS, run_worker, write_csv, write_json
from .training import HORIZONS, SEEDS, load_splits, to_discharge
from .uncertainty import clip_lower, ensemble_quantiles


def rolling_arima(splits):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    train, val = splits[1]
    outlet = train.sites.index(TARGET)
    # Recover the initial days before the first h1 target from the first input window.
    observed = to_discharge(np.concatenate((train.x[0, :, outlet, 0], train.y, val.y)))
    assert (observed > 0).all(), "Log discharge requires positive observations"
    log_discharge = np.log(observed)
    log_train = log_discharge[:len(train.y) + train.x.shape[1]]
    candidates = []
    for p, q in product(range(4), repeat=2):
        fit = SARIMAX(log_train, order=(p, 0, q), trend="c").fit(disp=False, maxiter=1000)
        candidates.append((fit.aic, p, q, fit))
    aic, p, q, fitted = min((item for item in candidates if item[3].mle_retvals["converged"]
                             and np.isfinite(item[0])), key=lambda item: item[:3])
    # The predicted state at index t uses observations only through t - 1.
    filtered = SARIMAX(log_discharge, order=(p, 0, q), trend="c").filter(fitted.params)
    state_space = filtered.model.ssm
    def constant_matrix(name, dimensions):
        matrix = state_space[name]
        return matrix[..., 0] if matrix.ndim > dimensions else matrix

    transition = constant_matrix("transition", 2)
    intercept = constant_matrix("state_intercept", 1)[:, None]
    design = constant_matrix("design", 2)
    offset = constant_matrix("obs_intercept", 1)[:, None]
    calendar = TRAIN.append(VALIDATION).to_numpy()

    points = {}
    for horizon in HORIZONS:
        validation = splits[horizon][1]
        np.testing.assert_array_equal(validation.dates, val.dates)
        origins = np.searchsorted(calendar, validation.inputs[:, -1])
        state = filtered.predicted_state[:, origins + 1]
        for _ in range(horizon - 1):
            state = intercept + transition @ state
        points[horizon] = np.exp((offset + design @ state).ravel())
    info = {"order": [p, 0, q], "aic": float(aic), "scale": "log_discharge",
            "candidates": [{"order": [cp, 0, cq], "aic": float(score) if np.isfinite(score) else None,
                            "converged": bool(fit.mle_retvals["converged"])}
                           for score, cp, cq, fit in candidates]}
    return points, info

def prediction_rows(name, horizon, seed, split, point, lower=None, upper=None):
    observed = to_discharge(split.y)
    return (pd.DataFrame(dict(model=name, horizon=horizon, seed=seed, date=split.dates,
                              observed=observed, predicted=point, lower95=lower, upper95=upper)),
            dict(model=name, horizon=horizon, seed=seed, **evaluate(observed, point, lower, upper)))


def summarize(metrics):
    keys = ["model", "horizon"]
    names = [*POINT_METRICS, *INTERVAL_METRICS]
    seed_scores = metrics[metrics.seed != "ensemble"].groupby(keys)[names].agg(["mean", "std"])
    seed_scores.columns = [f"{metric}_{statistic}" for metric, statistic in seed_scores.columns]
    ensemble = metrics[metrics.seed == "ensemble"].drop(columns="seed")
    return ensemble.merge(seed_scores.reset_index(), on=keys, how="left")


def run_final():
    selected = json.loads((RESULTS / "selected_configurations.json").read_text())
    splits = {horizon: load_splits(horizon) for horizon in HORIZONS}
    predictions, scores, runs, medians = [], [], [], []

    def record(name, horizon, seed, point, lower=None, upper=None):
        if lower is not None:
            lower = clip_lower(lower)
        daily, row = prediction_rows(name, horizon, seed, splits[horizon][1], point, lower, upper)
        predictions.append(daily)
        scores.append(row)

    for name, horizon in product(MODELS, HORIZONS):
        points, draws = [], []
        for seed in SEEDS:
            path = run_worker(name, selected[name]["config"], horizon, seed)
            with np.load(path) as data:
                point = data["point"]
                lower = upper = None
                run = dict(model=name, horizon=horizon, seed=seed, epochs=int(data["epochs"]),
                           best_epoch=int(data["best_epoch"]), seconds=float(data["seconds"]))
                if name in MC_MODELS:
                    draws.append(data["draws"])
                    lower, upper = data["lower"], data["upper"]
                    run["residual_variance"] = float(data["variance"])
                runs.append(run)
                points.append(point)
                record(name, horizon, seed, point, lower, upper)
        interval = (None, None)
        if draws:
            lower, median, upper = ensemble_quantiles(draws, to_discharge, (2.5, 50, 97.5))
            interval = (lower, upper)
            medians.append(pd.DataFrame(dict(model=name, horizon=horizon,
                                             date=splits[horizon][1].dates, median=median)))
        record(name, horizon, "ensemble", np.mean(points, axis=0), *interval)

    start = perf_counter()
    arima, info = rolling_arima(splits)
    info["seconds"] = perf_counter() - start
    for horizon, point in arima.items():
        record("ARIMA", horizon, "ensemble", point)
    metrics = pd.DataFrame(scores)
    write_csv(pd.concat(predictions, ignore_index=True), RESULTS / "validation_predictions.csv")
    write_csv(pd.concat(medians, ignore_index=True), RESULTS / "validation_medians.csv")
    write_csv(metrics, RESULTS / "validation_metrics.csv")
    write_csv(summarize(metrics), RESULTS / "validation_summary.csv")
    write_csv(pd.DataFrame(runs), RESULTS / "final_training.csv")
    write_json(info, RESULTS / "arima_order.json")
