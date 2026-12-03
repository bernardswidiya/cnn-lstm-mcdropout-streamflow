"""English, 300 dpi figures for the modeling notebook."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ROOT
from .models import MC_MODELS, MODELS

FIGURES = ROOT / "figures"
LABELS = (*MODELS, "ARIMA")
COLORS = dict(zip(LABELS, ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6B6B6B"), strict=True))
FLOW = "Discharge (m³/s)"


def save_figure(figure, filename):
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / filename, dpi=300, bbox_inches="tight")
    return figure


def search_figure(scores, selected):
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True,
                               layout="constrained")
    for name, axis in zip(MODELS, axes.flat, strict=True):
        rows = scores[scores.model == name].sort_values("point")
        axis.errorbar(rows.point, rows.mean_NSE, yerr=rows.sd_NSE, fmt="o",
                      color=COLORS[name], capsize=2)
        axis.axvline(selected[name]["point"], color="black", linestyle=":", label="Selected point")
        axis.set(title=name, xticks=np.arange(1, 14))
    axes[0, 0].legend(frameon=False)
    figure.supxlabel("Hyperparameter point (13 = reference)")
    figure.supylabel("Mean validation NSE ± seed SD")
    return save_figure(figure, "modeling_search.png")


def linear_fit(rows):
    return np.polyfit(rows.observed, rows.predicted, 1)


def scatter_figure(daily, summary):
    data = daily[daily.horizon.eq(1)]
    scores = summary[summary.horizon.eq(1)].set_index("model")
    values = data[["observed", "predicted"]].to_numpy()
    limits = (min(0, values.min()), values.max() * 1.04)
    figure, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True,
                               layout="constrained")
    figure.get_layout_engine().set(h_pad=0.14)
    for name, axis in zip(LABELS, axes.flat):
        rows = data[data.model == name]
        score = scores.loc[name]
        axis.scatter(rows.observed, rows.predicted, s=8, alpha=0.45, color=COLORS[name],
                     edgecolors="none")
        axis.plot(limits, limits, ls="--", color="#555555", lw=1, label="1:1 line")
        slope, intercept = linear_fit(rows)
        axis.plot(limits, intercept + slope * np.asarray(limits), color="#B32629",
                  lw=1.1, label="Linear fit")
        axis.set(title=name, xlim=limits, ylim=limits, aspect="equal")
        axis.tick_params(labelbottom=True, labelleft=True)
        axis.text(0.04, 0.96, f"NSE = {score.NSE:.4f}\nRMSE = {score.RMSE:.4f} m³/s",
                  transform=axis.transAxes, va="top", fontsize=9)
        axis.legend(frameon=False, fontsize=8, loc="lower right")
    axes[-1, -1].set_visible(False)
    figure.supxlabel("Observed discharge (m³/s)")
    figure.supylabel("Predicted discharge (m³/s)")
    return save_figure(figure, "validation_scatter_h1.png")


def flood_window(daily, medians):
    observed = daily[(daily.model == MC_MODELS[0]) & daily.horizon.eq(1)]
    peak = observed.loc[observed.observed.idxmax(), "date"]
    days = daily[daily.model.isin(MC_MODELS) & daily.date.between(
        peak - pd.Timedelta(days=14), peak + pd.Timedelta(days=14)
    )].merge(medians, on=["model", "horizon", "date"], how="left", validate="one_to_one")
    if days["median"].isna().any():
        raise ValueError("Missing predictive medians for the flood window")
    return days, peak


def flood_figure(daily, medians):
    days, peak = flood_window(daily, medians)
    figure, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True, sharey="row",
                               layout="constrained")
    for horizon, row_axes in enumerate(axes, start=1):
        for name, axis in zip(MC_MODELS, row_axes, strict=True):
            rows = days[(days.horizon == horizon) & (days.model == name)].sort_values("date")
            lower = np.clip(rows.lower95, 0, None)
            band = axis.fill_between(rows.date, lower, rows.upper95, color=COLORS[name],
                                     alpha=0.20, label="95% prediction interval")
            median, = axis.plot(rows.date, rows["median"], color=COLORS[name], lw=1.7,
                                label="Predictive median")
            observed_line, = axis.plot(rows.date, rows.observed, color="black", lw=1.5,
                                       label="Observed")
            axis.set_title(f"{name} · {horizon}-day horizon")
            axis.legend(handles=[observed_line, median, band], frameon=False, fontsize=8)
    axes[-1, 0].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    figure.supxlabel(f"Validation target date ({peak:%Y})")
    figure.supylabel(FLOW)
    return save_figure(figure, "validation_flood.png"), peak


def horizon_figure(summary):
    figure, axis = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    for name in LABELS:
        rows = summary[summary.model == name].sort_values("horizon")
        axis.plot(rows.horizon, rows.NSE, "o-", color=COLORS[name], label=name)
    axis.set(xlabel="Horizon (days)", ylabel="Ensemble validation NSE", xticks=[1, 2, 3])
    axis.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    return save_figure(figure, "validation_nse.png")


def architecture_figure(name, model):
    """Draw the actual layer sequence and tensor sizes of a selected model."""
    from matplotlib.patches import FancyBboxPatch

    figure, axis = plt.subplots(figsize=(7, 0.82 * len(model.layers) + 1.1), layout="constrained")
    axis.set(xlim=(0, 1), ylim=(-0.65, len(model.layers) - 0.35))
    axis.set_title(f"{name} architecture", fontsize=17, weight="bold", pad=12)
    axis.axis("off")
    for index, layer in enumerate(model.layers):
        kind = type(layer).__name__
        shape = " × ".join(str(size) for size in layer.output.shape[1:])
        label = "Input" if kind == "InputLayer" else kind
        if kind in ("TimeDistributed", "Conv2D"):
            convolution = layer.layer if kind == "TimeDistributed" else layer
            kernel = " × ".join(map(str, convolution.kernel_size))
            prefix = "TimeDistributed " if kind == "TimeDistributed" else ""
            label = f"{prefix}Conv2D ({kernel}, {convolution.filters} filters)"
        elif kind in ("Dense", "LSTM"):
            label = f"{kind} ({layer.units})"
        elif kind == "Dropout":
            label = f"Dropout ({layer.rate:.0%})"
            if name in MC_MODELS:
                label += " · active in MC inference"

        y = len(model.layers) - 1 - index
        if index:
            axis.annotate("", (0.5, y + 0.35), (0.5, y + 0.66),
                          arrowprops={"arrowstyle": "->", "color": "#50627a", "lw": 1.3})
        accent = kind == "Dropout" and name in MC_MODELS
        patch = FancyBboxPatch((0.12, y - 0.33), 0.76, 0.66, boxstyle="round,pad=0.02",
                               edgecolor="#9a621d" if accent else "#355b80",
                               facecolor="#fff0da" if accent else "#edf4fb")
        axis.add_patch(patch)
        axis.text(0.5, y + 0.07, label, ha="center", va="center", fontsize=10, weight="bold")
        axis.text(0.5, y - 0.15, shape, ha="center", va="center", fontsize=9, color="#354863")
    filename = f"architecture_{name.lower().replace('-', '_').replace(' ', '_')}.png"
    return save_figure(figure, filename)
