"""Held-out evaluation (notebook 04): guarded data access, inference, and the protocol analyses.

Test tensors (``test_h*.npz``) and test-period rows of the outlet record are reachable only through
``evaluation_split`` and ``outlet_record`` with ``allow_test=True``. Notebook 04 passes that flag only
when RUN_TEST is True. With ``split="validation"`` the same code runs on the validation period.
"""
import json
import warnings

import numpy as np
import pandas as pd

from .data import MODELS as MODEL_DIR, PROCESSED, RAW, TARGET, TEST, TRAIN, VALIDATION
from .features import CHANNELS, STATIC_CHANNELS
from .metrics import evaluate
from .models import MC_MODELS, MODELS, build_model, model_inputs
from .search import RESULTS
from .training import HORIZONS, SEEDS, Split, to_discharge
from .uncertainty import clip_lower, ensemble_quantiles, predictive_draws
from .validation import summarize

LABELS = (*MODELS, "ARIMA")
PERIODS = {"validation": VALIDATION, "test": TEST}
ARCHIVES = {"validation": "val", "test": "test"}
CFS_TO_M3S = 0.0283168466
REGIMES = ("low", "medium", "high")
TERCILES = (74.47, 179.53)  # training terciles of outlet discharge (m3/s), notebook 02
BOOTSTRAP_SEED, N_BOOT, MAIN_BLOCK = 20261204, 2000, 192  # Politis-White block length (notebook 03)
BLOCK_LENGTHS = (30, 90, MAIN_BLOCK)
PAIRS = (("CNN-LSTM", "Temporal LSTM"), ("LSTM", "Temporal LSTM"), ("CNN-LSTM", "LSTM"),
         ("CNN-LSTM", "CNN"), ("CNN-LSTM", "ARIMA"))
FAMILY = len(PAIRS) * len(HORIZONS)
ALPHA = 0.05 / FAMILY
CALIBRATION_TOLERANCE = 0.02
FLOOD_HALF_WINDOW = 15
OCCLUSION_VALUE = 0.0
DYNAMIC_CHANNELS = tuple(c for c in CHANNELS if c not in STATIC_CHANNELS)
WEIGHT_COUNT = len(MODELS) * len(HORIZONS) * len(SEEDS)


class TestDataClosed(Exception):
    """Raised in notebook 04 while RUN_TEST is False, so that a full run stops before any test data are read."""

    def _render_traceback_(self):
        return ["Test data stay closed (RUN_TEST = False); execution stops here."]


def check_split(split, allow_test):
    if split not in PERIODS:
        raise ValueError(f"Unknown split: {split}")
    if split == "test" and allow_test is not True:
        raise PermissionError("Test data stay closed: set RUN_TEST = True in notebook 04")


def slug(name):
    return name.lower().replace(" ", "_")


# ---------------------------------------------------------------------------------------- data access

def evaluation_split(horizon, split, *, allow_test=False):
    """Tensor archive of the evaluation period, with the same checks as `training.load_splits`."""
    check_split(split, allow_test)
    if horizon not in HORIZONS:
        raise ValueError(f"Unsupported horizon: {horizon}")
    period = PERIODS[split]
    cutoff = period[-1].to_datetime64()
    with np.load(PROCESSED / f"{ARCHIVES[split]}_h{horizon}.npz", allow_pickle=False) as archive:
        dates, inputs = archive["target_dates"], archive["input_dates"]
        assert (dates <= cutoff).all() and (inputs <= cutoff).all(), "Date after the evaluation period"
        np.testing.assert_array_equal(dates, period.to_numpy())
        np.testing.assert_array_equal(
            inputs, dates[:, None] - (horizon + np.arange(7, -1, -1)).astype("timedelta64[D]"))
        x, y = archive["X"], archive["y"]
        sites, channels = tuple(archive["sites"]), tuple(archive["channels"])
    assert x.shape == (len(period), 8, 17, 13) and y.shape == (len(period),)
    assert np.isfinite(x).all() and np.isfinite(y).all(), "Missing values in the evaluation tensors"
    assert len(sites) == len(set(sites)) == 17 and TARGET in sites and channels == CHANNELS
    return Split(x, y, dates, inputs, sites, channels)


def outlet_record(split, *, allow_test=False):
    """Outlet discharge (m3/s) and quality codes from the first record to the last day of `split`.

    The file is read line by line and reading stops at the first row after that day, so later rows
    are never parsed.
    """
    check_split(split, allow_test)
    last = PERIODS[split][-1].strftime("%Y-%m-%d")
    rows = []
    with open(RAW / "discharge" / f"dv_{TARGET}.rdb") as handle:
        lines = (line.rstrip("\n").split("\t") for line in handle
                 if line.strip() and not line.startswith("#"))
        header = next(lines)
        next(lines)  # column formats
        day = header.index("datetime")
        for row in lines:
            if row == header or len(row) != len(header) or row[0].endswith("s"):
                continue
            if row[day] > last:
                break
            rows.append(row)
    table = pd.DataFrame(rows, columns=header)
    assert table["site_no"].eq(TARGET).all() and table["datetime"].is_monotonic_increasing
    table.index = pd.DatetimeIndex(pd.to_datetime(table["datetime"]), name="date")
    table = table.loc[~table.index.duplicated()]
    field = next(column for column in header if column.endswith("_00060_00003"))
    flow = pd.to_numeric(table[field], errors="coerce") * CFS_TO_M3S
    return flow, table[field + "_cd"]


def regime_index(flow, thresholds):
    """Regime 0/1/2 by training terciles; a value on a threshold belongs to the lower regime."""
    return np.digitize(flow, thresholds, right=True)


# ------------------------------------------------------------------------------------------ inference

def load_network(name, horizon, seed, network):
    with warnings.catch_warnings():  # weights only; the stored optimizer state is not needed
        warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")
        network.load_weights(MODEL_DIR / f"{slug(name)}_h{horizon}_s{seed}.weights.h5")
    return network


def prediction_frame(name, horizon, seed, split, point, lower=None, upper=None):
    frame = pd.DataFrame(dict(model=name, horizon=horizon, seed=seed, date=split.dates,
                              observed=to_discharge(split.y), predicted=point))
    frame["lower95_raw"] = np.nan if lower is None else lower
    frame["lower95"] = np.nan if lower is None else clip_lower(lower)
    frame["upper95"] = np.nan if upper is None else upper
    return frame


def median_frame(name, horizon, split, median):
    return pd.DataFrame(dict(model=name, horizon=horizon, date=split.dates, median=median))


def neural_forecasts(evaluation, training, selected, runs, progress=None):
    """Deterministic forecasts of 8 seeds and MC Dropout intervals from the fixed weights.

    sigma_s^2 is the stored training residual variance (`final_training.csv`); it is recomputed only
    as a check. The TensorFlow seed is set to the model seed and the sampling network is built after
    it, so repeated runs give the same draws.
    """
    import tensorflow as tf

    runs = runs.set_index(["model", "horizon", "seed"]).sort_index()
    frames, medians, checks = [], [], []
    for name in MODELS:
        config = selected[name]["config"]
        network = build_model(name, config)
        for h in HORIZONS:
            split, inputs = evaluation[h], model_inputs(name, evaluation[h])
            points, draws = [], []
            for seed in SEEDS:
                load_network(name, h, seed, network)
                points.append(to_discharge(network.predict(inputs, batch_size=config["batch"], verbose=0).ravel()))
                lower = upper = None
                if name in MC_MODELS:
                    variance = float(runs.loc[(name, h, seed), "residual_variance"])
                    fitted = network.predict(model_inputs(name, training[h]), batch_size=config["batch"],
                                             verbose=0).ravel()
                    checks.append(dict(model=name, horizon=h, seed=seed, sigma_squared_stored=variance,
                                       sigma_squared_recomputed=np.var(training[h].y.astype(np.float64) - fitted)))
                    # Dropout seed generators are initialised when a model is built, so the sampler is
                    # rebuilt after seeding; this makes the draws repeatable.
                    tf.keras.utils.set_random_seed(seed)
                    sampler = load_network(name, h, seed, build_model(name, config))
                    draws.append(predictive_draws(sampler, inputs, variance, seed))
                    del sampler
                    lower, upper = np.percentile(to_discharge(draws[-1]), (2.5, 97.5), axis=0)
                frames.append(prediction_frame(name, h, str(seed), split, points[-1], lower, upper))
                if progress:
                    progress(name, h, seed)
            interval = (None, None)
            if draws:
                lower, median, upper = ensemble_quantiles(draws, to_discharge, (2.5, 50, 97.5))
                interval = (lower, upper)
                medians.append(median_frame(name, h, split, median))
                del draws
            frames.append(prediction_frame(name, h, "ensemble", split, np.mean(points, axis=0), *interval))
    return pd.concat(frames, ignore_index=True), pd.concat(medians, ignore_index=True), pd.DataFrame(checks)


def arima_forecasts(training_h1, earlier, evaluation, calendar):
    """ARIMA with the stored training parameters, filtered through every observation up to issue day t.

    `earlier` holds the h1 splits between training and the evaluation period (none for validation).
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    order = tuple(json.loads((RESULTS / "arima_order.json").read_text())["order"])
    estimates = pd.read_csv(RESULTS / "arima_parameters.csv").set_index("parameter")["estimate"]
    outlet = training_h1.sites.index(TARGET)
    observed = to_discharge(np.concatenate((training_h1.x[0, :, outlet, 0], training_h1.y,
                                            *(split.y for split in earlier), evaluation[1].y)))
    assert len(observed) == len(calendar) and (observed > 0).all()
    model = SARIMAX(np.log(observed), order=order, trend="c")
    filtered = model.filter(estimates.reindex(model.param_names).to_numpy())
    ssm = filtered.model.ssm

    def constant(name, dimensions):
        matrix = ssm[name]
        return matrix[..., 0] if matrix.ndim > dimensions else matrix

    transition, design = constant("transition", 2), constant("design", 2)
    intercept, offset = constant("state_intercept", 1)[:, None], constant("obs_intercept", 1)[:, None]
    frames = []
    for h in HORIZONS:
        split = evaluation[h]
        np.testing.assert_array_equal(split.dates, evaluation[1].dates)
        origins = np.searchsorted(calendar.to_numpy(), split.inputs[:, -1])
        state = filtered.predicted_state[:, origins + 1]  # uses observations through issue day t
        for _ in range(h - 1):
            state = intercept + transition @ state
        frames.append(prediction_frame("ARIMA", h, "ensemble", split, np.exp((offset + design @ state).ravel())))
    return pd.concat(frames, ignore_index=True)


def occlusion(evaluation, selected):
    """Change in ensemble NSE when one dynamic channel (all gauges) or one gauge (all dynamic channels)
    is set to the neutral value 0 on the standardized scale. Deterministic forecasts, no retraining."""
    gauges = list(evaluation[1].sites)
    dynamic = [CHANNELS.index(c) for c in DYNAMIC_CHANNELS]
    variants = ["none", *DYNAMIC_CHANNELS, *(f"gauge:{g}" for g in gauges)]
    rows = []
    for name in MC_MODELS:
        config = selected[name]["config"]
        network = build_model(name, config)
        for h in HORIZONS:
            split = evaluation[h]
            observed = to_discharge(split.y)
            forecasts = {variant: [] for variant in variants}
            for seed in SEEDS:
                load_network(name, h, seed, network)
                for variant in variants:
                    x = split.x.copy()
                    if variant.startswith("gauge:"):
                        x[:, :, gauges.index(variant.removeprefix("gauge:")), dynamic] = OCCLUSION_VALUE
                    elif variant != "none":
                        x[..., CHANNELS.index(variant)] = OCCLUSION_VALUE
                    forecasts[variant].append(  # CNN-LSTM and LSTM read the full tensor
                        to_discharge(network.predict(x, batch_size=config["batch"], verbose=0).ravel()))
            full = evaluate(observed, np.mean(forecasts["none"], axis=0))["NSE"]
            for variant in variants[1:]:
                occluded = evaluate(observed, np.mean(forecasts[variant], axis=0))["NSE"]
                kind, _, unit = variant.rpartition(":")
                rows.append(dict(model=name, horizon=h, kind="gauge" if kind else "channel", unit=unit,
                                 NSE_full=full, NSE_occluded=occluded, delta_NSE=full - occluded))
    table = pd.DataFrame(rows)
    channels = table[table.kind.eq("channel")].drop(columns="kind").rename(columns={"unit": "channel"})
    gauges_table = table[table.kind.eq("gauge")].drop(columns="kind").rename(columns={"unit": "gauge"})
    return channels.reset_index(drop=True), gauges_table.reset_index(drop=True)


# ------------------------------------------------------------------------------------------- analyses

def ensemble_rows(daily, name, h):
    rows = daily.loc[daily.model.eq(name) & daily.horizon.eq(h) & daily.seed.eq("ensemble")]
    return rows.sort_values("date").reset_index(drop=True)


def scores(rows, mask=None):
    rows = rows if mask is None else rows.loc[mask]
    if rows.lower95.notna().all():
        return evaluate(rows.observed.to_numpy(), rows.predicted.to_numpy(),
                        rows.lower95.to_numpy(), rows.upper95.to_numpy())
    return {**evaluate(rows.observed.to_numpy(), rows.predicted.to_numpy()), "PICP95": np.nan, "MPIW95": np.nan}


def metric_table(daily):
    """Scores per model, horizon and seed (ensemble included), as `validation_metrics.csv`."""
    rows = []
    for (name, h, seed), group in daily.groupby(["model", "horizon", "seed"], sort=False):
        bounds = ((group.lower95.to_numpy(), group.upper95.to_numpy()) if group.lower95.notna().all()
                  else (None, None))
        rows.append(dict(model=name, horizon=h, seed=seed,
                         **evaluate(group.observed.to_numpy(), group.predicted.to_numpy(), *bounds)))
    return pd.DataFrame(rows)


def clip_table(daily):
    rows = []
    for name in MC_MODELS:
        for h in HORIZONS:
            r = ensemble_rows(daily, name, h)
            before = evaluate(r.observed.to_numpy(), r.predicted.to_numpy(), r.lower95_raw.to_numpy(),
                              r.upper95.to_numpy())
            after = scores(r)
            rows.append(dict(model=name, horizon=h, days_clipped=int((r.lower95_raw < 0).sum()), days=len(r),
                             PICP95_before=before["PICP95"], PICP95_after=after["PICP95"],
                             MPIW95_before=before["MPIW95"], MPIW95_after=after["MPIW95"],
                             MPIW95_change_pct=100 * (after["MPIW95"] / before["MPIW95"] - 1)))
    return pd.DataFrame(rows)


def calibration_status(picp):
    if abs(picp - 0.95) <= CALIBRATION_TOLERANCE:
        return "calibrated"
    return "too narrow" if picp < 0.95 else "too wide"


def regime_table(daily, labels):
    rows = []
    for name in LABELS:
        for h in HORIZONS:
            r = ensemble_rows(daily, name, h)
            regime = labels.reindex(r.date).to_numpy()
            for value in REGIMES:
                mask = regime == value
                rows.append(dict(model=name, horizon=h, regime=value, days=int(mask.sum()),
                                 mean_observed=r.observed[mask].mean(), **scores(r, mask)))
    table = pd.DataFrame(rows)
    table["calibration"] = [calibration_status(p) if np.isfinite(p) else None for p in table.PICP95]
    return table


def calibration_table(daily, regimes):
    rows = []
    for name in MC_MODELS:
        for h in HORIZONS:
            rows.append(dict(model=name, horizon=h, regime="all", PICP95=scores(ensemble_rows(daily, name, h))["PICP95"]))
            for value in REGIMES:
                picp = regimes.set_index(["model", "horizon", "regime"]).loc[(name, h, value), "PICP95"]
                rows.append(dict(model=name, horizon=h, regime=value, PICP95=picp))
    table = pd.DataFrame(rows)
    table["status"] = table.PICP95.map(calibration_status)
    return table


def block_indices(n, block, repeats, rng):
    """Moving-block resample indices: ceil(n / block) random starts, consecutive days, cut to n."""
    starts = rng.integers(0, n - block + 1, size=(repeats, -(-n // block)))
    return (starts[..., None] + np.arange(block)).reshape(repeats, -1)[:, :n]


def resampled_nse(y, y_hat):
    return 1 - np.square(y - y_hat).sum(axis=1) / np.square(y - y.mean(axis=1, keepdims=True)).sum(axis=1)


def resampled_rmse(y, y_hat):
    return np.sqrt(np.square(y - y_hat).mean(axis=1))


def resampled_mae(y, y_hat):
    return np.abs(y - y_hat).mean(axis=1)


def verdict(lower, upper):
    return "A better" if lower > 0 else "B better" if upper < 0 else "not significant"


def bootstrap(daily, keep=None, blocks=BLOCK_LENGTHS):
    """Paired moving-block bootstrap of the five pairs; one index set per block length for all models
    and horizons. NSE differences A - B; RMSE and MAE differences B - A (positive = A better);
    PICP95 percentile interval for the MC models. `keep` restricts the days (A:e sensitivity)."""
    observed, predicted, covered, point = {}, {}, {}, {}
    for h in HORIZONS:
        for name in LABELS:
            r = ensemble_rows(daily, name, h)
            r = r if keep is None else r.loc[keep.reindex(r.date).to_numpy()]
            predicted[name, h] = r.predicted.to_numpy()
            point[name, h] = scores(r)
            observed.setdefault(h, r.observed.to_numpy())
            np.testing.assert_array_equal(observed[h], r.observed.to_numpy())
            if name in MC_MODELS:
                covered[name, h] = ((r.lower95 <= r.observed) & (r.observed <= r.upper95)).to_numpy(float)
    n = len(observed[1])
    nse_rows, support_rows, picp_rows = [], [], []
    for block in blocks:
        index = block_indices(n, block, N_BOOT, np.random.default_rng(BOOTSTRAP_SEED))
        for h in HORIZONS:
            y = observed[h][index]
            nse = {name: resampled_nse(y, predicted[name, h][index]) for name in LABELS}
            if block == MAIN_BLOCK:
                for metric, function in (("RMSE", resampled_rmse), ("MAE", resampled_mae)):
                    errors = {name: function(y, predicted[name, h][index]) for name in LABELS}
                    for a, b in PAIRS:
                        draws = errors[b] - errors[a]
                        lower, upper = np.percentile(draws, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
                        lower95, upper95 = np.percentile(draws, [2.5, 97.5])
                        support_rows.append(dict(metric=metric, A=a, B=b, horizon=h,
                                                 delta_m3s=point[b, h][metric] - point[a, h][metric],
                                                 lower_bonferroni=lower, upper_bonferroni=upper,
                                                 verdict=verdict(lower, upper), lower95=lower95, upper95=upper95,
                                                 verdict_uncorrected=verdict(lower95, upper95)))
                for name in MC_MODELS:
                    draws = covered[name, h][index].mean(axis=1)
                    lower95, upper95 = np.percentile(draws, [2.5, 97.5])
                    picp_rows.append(dict(model=name, horizon=h, PICP95=point[name, h]["PICP95"],
                                          lower95=lower95, upper95=upper95,
                                          contains_nominal=bool(lower95 <= 0.95 <= upper95)))
            for a, b in PAIRS:
                draws = nse[a] - nse[b]
                lower, upper = np.percentile(draws, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
                lower95, upper95 = np.percentile(draws, [2.5, 97.5])
                nse_rows.append(dict(block_days=block, A=a, B=b, horizon=h,
                                     delta_NSE=point[a, h]["NSE"] - point[b, h]["NSE"],
                                     lower_bonferroni=lower, upper_bonferroni=upper, verdict=verdict(lower, upper),
                                     lower95=lower95, upper95=upper95, verdict_uncorrected=verdict(lower95, upper95)))
    return pd.DataFrame(nse_rows), pd.DataFrame(support_rows), pd.DataFrame(picp_rows), n


def flood_event(daily, medians, flow):
    """Window of +/- 15 days around the highest observed day of the period (CNN-LSTM interval and median)."""
    peak = flow.idxmax()
    window = slice(peak - pd.Timedelta(days=FLOOD_HALF_WINDOW), peak + pd.Timedelta(days=FLOOD_HALF_WINDOW))
    rows, days = [], []
    for h in HORIZONS:
        r = ensemble_rows(daily, "CNN-LSTM", h).set_index("date")
        m = medians.loc[medians.model.eq("CNN-LSTM") & medians.horizon.eq(h)].set_index("date")["median"]
        event = r.loc[window].assign(median=m.loc[window])
        days.append(event.reset_index().assign(horizon=h))
        top = event.loc[peak]
        rows.append(dict(horizon=h, peak_date=peak, window_days=len(event),
                         window_PICP95=event.observed.between(event.lower95, event.upper95).mean(),
                         peak_observed=top.observed, peak_median=top["median"], peak_lower95=top.lower95,
                         peak_upper95=top.upper95, peak_covered=bool(top.lower95 <= top.observed <= top.upper95),
                         median_peak_error_m3s=top["median"] - top.observed,
                         median_peak_error_pct=100 * (top["median"] - top.observed) / top.observed))
    return pd.DataFrame(rows), pd.concat(days, ignore_index=True)


def regression_h1(daily):
    """Least-squares line of forecast on observation at h1 (slope 1 and intercept 0 = no bias)."""
    rows = []
    for name in LABELS:
        r = ensemble_rows(daily, name, 1)
        slope, intercept = np.polyfit(r.observed, r.predicted, 1)
        rows.append(dict(model=name, horizon=1, slope=slope, intercept_m3s=intercept))
    return pd.DataFrame(rows)


def estimated_sensitivity(daily, codes, bootstrap_main):
    """Metrics and NSE comparisons without target days whose outlet code contains 'e' (A:e)."""
    estimated = codes.str.split(":").map(lambda parts: "e" in parts)
    keep = ~estimated
    rows = []
    for name in LABELS:
        for h in HORIZONS:
            r = ensemble_rows(daily, name, h)
            mask = keep.reindex(r.date).to_numpy()
            full, reduced = scores(r), scores(r, mask)
            rows.append(dict(model=name, horizon=h, days=len(r), estimated_days=int((~mask).sum()),
                             **{f"{k}_all": v for k, v in full.items()},
                             **{f"{k}_without_estimated": v for k, v in reduced.items()}))
    comparison, _, _, _ = bootstrap(daily, keep=keep, blocks=(MAIN_BLOCK,))
    merged = bootstrap_main.merge(comparison, on=["A", "B", "horizon"], suffixes=("_all", "_without_estimated"))
    merged["sign_changed"] = np.sign(merged.delta_NSE_all) != np.sign(merged.delta_NSE_without_estimated)
    merged["verdict_changed"] = merged.verdict_all != merged.verdict_without_estimated
    columns = ["A", "B", "horizon", "delta_NSE_all", "verdict_all", "delta_NSE_without_estimated",
               "lower_bonferroni_without_estimated", "upper_bonferroni_without_estimated",
               "verdict_without_estimated", "sign_changed", "verdict_changed"]
    return pd.DataFrame(rows), merged[columns], estimated


def analyse(daily, medians, flow, codes, thresholds):
    """All protocol analyses on one set of daily forecasts of the evaluation period."""
    labels = pd.Series(np.asarray(REGIMES)[regime_index(flow.to_numpy(), thresholds)], index=flow.index)
    metrics = metric_table(daily)
    regimes = regime_table(daily, labels)
    significance, support, picp, n_days = bootstrap(daily)
    main = significance[significance.block_days.eq(MAIN_BLOCK)].drop(columns="block_days")
    event, event_days = flood_event(daily, medians, flow)
    estimated, estimated_comparison, estimated_days = estimated_sensitivity(daily, codes, main)
    return dict(metrics=metrics, summary=summarize(metrics), clip=clip_table(daily), regimes=regimes,
                calibration=calibration_table(daily, regimes), significance=significance, support=support,
                picp=picp, flood=event, flood_days=event_days, regression=regression_h1(daily),
                estimated=estimated, estimated_comparison=estimated_comparison, labels=labels,
                estimated_days=estimated_days, n_days=n_days)
