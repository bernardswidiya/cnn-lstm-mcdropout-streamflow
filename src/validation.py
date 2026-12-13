"""Daily validation products."""
from itertools import product
import json

import numpy as np
import pandas as pd

from .metrics import INTERVAL_METRICS, POINT_METRICS, evaluate
from .models import MC_MODELS, MODELS
from .search import RESULTS, run_worker, write_csv
from .training import HORIZONS, SEEDS, load_splits, to_discharge
from .uncertainty import clip_lower, ensemble_quantiles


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

    metrics = pd.DataFrame(scores)
    write_csv(pd.concat(predictions, ignore_index=True), RESULTS / "validation_predictions.csv")
    write_csv(pd.concat(medians, ignore_index=True), RESULTS / "validation_medians.csv")
    write_csv(metrics, RESULTS / "validation_metrics.csv")
    write_csv(summarize(metrics), RESULTS / "validation_summary.csv")
    write_csv(pd.DataFrame(runs), RESULTS / "final_training.csv")
