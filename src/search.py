"""Shared Latin hypercube design and resumable isolated training runs."""
from itertools import product
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .data import MODELS as MODEL_DIR, RESULTS, ROOT
from .metrics import evaluate
from .models import CONV_MODELS, MODELS
from .training import HORIZONS, load_splits, to_discharge

CACHE = RESULTS / "modeling_cache"
SPACE = {
    "filters": (64, 128),
    "units": (64, 128, 256),
    "dropout": (0.1, 0.25, 0.4),
    "learning_rate": (0.0003, 0.001, 0.003),
    "batch": (64, 128, 256),
}
REFERENCE = dict(filters=128, units=128, dropout=0.25, learning_rate=0.001, batch=256)


def latin_hypercube_design():
    """Return accepted unit-cube coordinates and their discrete configurations, including the reference."""
    sampler = qmc.LatinHypercube(d=len(SPACE), rng=np.random.default_rng(2026))
    while True:
        coordinates = sampler.random(12)
        configurations = [dict(zip(SPACE, (levels[int(np.rint(value * (len(levels) - 1)))]
                                           for value, levels in zip(row, SPACE.values(), strict=True)),
                                   strict=True))
                          for row in coordinates] + [REFERENCE.copy()]
        # Enforce uniqueness even after projecting out filters for non-CNN models.
        if len({tuple(config[key] for key in SPACE if key != "filters")
                for config in configurations}) == 13:
            return coordinates, configurations


def design():
    return latin_hypercube_design()[1]


def write_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def write_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run_worker(model, config, horizon, seed, *, point_id=None):
    final = point_id is None
    slug = model.lower().replace(" ", "_")
    name = f"{slug}_h{horizon}_s{seed}"
    if final:
        output = CACHE / "final" / f"{name}.npz"
        weights = MODEL_DIR / f"{name}.weights.h5"
    else:
        output = CACHE / "search" / f"p{point_id:02d}_{name}.npz"
        weights = None
    if output.is_file() and (weights is None or weights.is_file()):
        return output
    env = os.environ.copy()
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    env.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    env.setdefault("TF_NUM_INTEROP_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    args = [sys.executable, "-m", "src.training", model, json.dumps(config), str(horizon),
            str(seed), "--require-gpu", "--output", str(output)]
    if final:
        args += ["--final", "--weights", str(weights)]
    print(f"Training {model}, h{horizon}, seed {seed}, point {point_id}", flush=True)
    subprocess.run(args, cwd=ROOT, env=env, check=True)
    return output


def run_search():
    rows = []
    observed = {h: to_discharge(load_splits(h)[1].y) for h in HORIZONS}
    for model, (point_id, candidate) in product(MODELS, enumerate(design(), start=1)):
        config = {key: value for key, value in candidate.items()
                  if key != "filters" or model in CONV_MODELS}
        for horizon, seed in product(HORIZONS, range(3)):
            path = run_worker(model, config, horizon, seed, point_id=point_id)
            with np.load(path) as run:
                score = evaluate(observed[horizon], run["point"])["NSE"]
                rows.append(dict(model=model, point=point_id, reference=point_id == 13,
                                 **config, horizon=horizon, seed=seed, NSE=score,
                                 epochs=int(run["epochs"]), best_epoch=int(run["best_epoch"]),
                                 seconds=float(run["seconds"])))
    trials = pd.DataFrame(rows)
    by_seed = trials.groupby(["model", "point", "seed"], sort=False)["NSE"].mean()
    scores = by_seed.groupby(["model", "point"], sort=False).agg(
        mean_NSE="mean", sd_NSE="std"
    ).reset_index()
    settings = trials.drop_duplicates(["model", "point"])[
        ["model", "point", "reference", *SPACE]
    ]
    per_horizon = trials.pivot_table(index=["model", "point"], columns="horizon", values="NSE")
    per_horizon.columns = [f"NSE_h{horizon}" for horizon in per_horizon.columns]
    summary = (settings.merge(scores).merge(per_horizon.reset_index())
               .sort_values(["model", "mean_NSE", "sd_NSE", "point"],
                            ascending=[True, False, True, True]))
    selected = {}
    for row in summary.drop_duplicates("model").to_dict("records"):
        config = {key: type(levels[0])(row[key]) for key, levels in SPACE.items()
                  if pd.notna(row[key])}
        selected[row["model"]] = {"point": row["point"], "config": config,
                                  "mean_NSE": row["mean_NSE"], "sd_NSE": row["sd_NSE"]}
    write_csv(trials, RESULTS / "search_trials.csv")
    write_csv(summary, RESULTS / "search_summary.csv")
    write_json(selected, RESULTS / "selected_configurations.json")
