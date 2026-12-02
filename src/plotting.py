"""English-language figures and training-only hydrologic diagnostics."""
import geopandas as gpd
import matplotlib.dates as mdates
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import rioxarray

from .data import DATES, RAW, ROOT, TARGET, TEST, TRAIN, VALIDATION, basins


def publish(figure, name):
    directory = ROOT / "figures"
    directory.mkdir(exist_ok=True)
    figure.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(figure)


def projected_points(table):
    return gpd.GeoSeries(gpd.points_from_xy(table.longitude, table.latitude),
                         index=table.index, crs=4326).to_crs(32617)


def study_map(gauges, stations):
    basin = basins([TARGET]).to_crs(32617)
    gauge_points, rain_points = projected_points(gauges), projected_points(stations)
    lines = gpd.read_file(RAW / "network/upstream_flowlines.json")
    attributes = pd.read_csv(RAW / "network/nhdplus_attributes.csv").set_index("comid")
    lines = lines.join(attributes[["streamorde", "gnis_name", "pathlength"]], on="nhdplus_comid")
    outside = gpd.read_file(RAW / "network/map_flowlines.json")
    outside = outside.loc[~outside.comid.astype(int).isin(lines.nhdplus_comid.astype(int))]
    lines = lines.loc[lines.streamorde >= 3].to_crs(32617)

    with rioxarray.open_rasterio(RAW / "dem/map_background.tif", masked=True) as raster:
        dem = raster.squeeze(drop=True).rio.reproject(32617)
    elevation = dem.to_numpy()
    dx, dy = map(abs, dem.rio.resolution())
    shade = LightSource(azdeg=315, altdeg=45).hillshade(
        np.where(np.isfinite(elevation), elevation, np.nanmean(elevation)),
        vert_exag=3, dx=dx, dy=dy)
    west, south, east, north = dem.rio.bounds()
    x0, y0, x1, y1 = basin.total_bounds
    x0, x1 = min(x0, rain_points.x.min()) - 8000, max(x1, rain_points.x.max()) + 15000
    y0, y1 = min(y0, rain_points.y.min()) - 8000, max(y1, rain_points.y.max()) + 8000

    figure, axis = plt.subplots(figsize=(13, 13 * (y1 - y0) / (x1 - x0)))
    relief = LinearSegmentedColormap.from_list("terrain_relief", ["#b9b9b9", "#ffffff"])
    axis.imshow(np.where(np.isfinite(elevation), shade, np.nan), cmap=relief, vmin=0, vmax=1,
                extent=(west, east, south, north), interpolation="bilinear")
    widths = {3: 0.55, 4: 0.9, 5: 1.45, 6: 2.3}
    blue, orange = "#3f7fb5", "#b95738"
    outside.to_crs(32617).plot(ax=axis, color="#aab4bb", alpha=.65,
                              linewidth=outside.streamorde.clip(3, 6).map(widths) * .75, zorder=1)
    basin.plot(ax=axis, facecolor="#f8fbfd", alpha=.84, edgecolor="none", zorder=2)
    basin.boundary.plot(ax=axis, color="#202a30", linewidth=1.25, zorder=4)
    legend = [Patch(facecolor="#f8fbfd", edgecolor="#202a30", label="Upper James River basin")]
    for order, reaches in lines.groupby("streamorde"):
        width = widths[int(order)]
        reaches.plot(ax=axis, color=blue, linewidth=width, zorder=3)
        legend.append(Line2D([], [], color=blue, lw=width, label=f"Stream order {int(order)}"))

    rain_points.plot(ax=axis, marker="o", markersize=30, facecolor="white",
                     edgecolor=orange, linewidth=1.25, zorder=5)
    gauge_points.plot(ax=axis, marker="^", markersize=57, color=blue, edgecolor="white", zorder=6)
    halo = [effects.withStroke(linewidth=2.5, foreground="white")]
    river_labels = {
        "James River": ("James", -7500, 4600),
        "Jackson River": ("Jackson", -4000, 9000),
        "Cowpasture River": ("Cowpasture", 9000, 3000),
        "Craig Creek": ("Craig Cr.", -2000, -3600),
        "Calfpasture River": ("Calfpasture", -16000, 6000),
        "Maury River": ("Maury", -14000, -3000),
        "Pedlar River": ("Pedlar", -20000, 3000),
        "Piney River": ("Piney", -5000, -7000),
        "Rockfish River": ("Rockfish", -7600, 1000),
        "Rivanna River": ("Rivanna", 4000, 6000),
        "Slate River": ("Slate", -1500, -5000),
        "Willis River": ("Willis", 0, 0),
    }
    for name, (label, shift_x, shift_y) in river_labels.items():
        reaches = lines.loc[lines.gnis_name.eq(name)]
        if reaches.empty:
            continue
        main = reaches.loc[reaches.streamorde.eq(reaches.streamorde.max())].sort_values("pathlength")
        point = main.geometry.iloc[len(main) // 2].interpolate(.5, normalized=True)
        axis.text(point.x + shift_x, point.y + shift_y, label, ha="center", va="center",
                  color="#285980", fontstyle="italic", fontsize=8, path_effects=halo, zorder=4)
    offsets = {"02027500": (-15, 3), "02027000": (6, 6), "02030000": (-3, 17),
               "02029000": (-16, -19), "02031000": (-16, 3)}
    for number, (site, point) in enumerate(gauge_points.items(), start=1):
        label = f"{number} Cartersville" if site == TARGET else str(number)
        leader = {"arrowprops": {"arrowstyle": "-", "lw": .7, "color": blue}} if site in {
            "02030000", "02029000"} else {}
        axis.annotate(label, (point.x, point.y), xytext=offsets.get(site, (5, 4)),
                      textcoords="offset points", color="#24557d", fontsize=9,
                      fontweight="bold", path_effects=halo, zorder=7, **leader)
    legend.extend([Line2D([], [], color="#aab4bb", label="Streams outside the basin"),
                   Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=orange,
                          label=f"GHCN-Daily rain gauges ({len(stations)})"),
                   Line2D([], [], marker="^", ls="", color=blue,
                          label=f"USGS streamgages ({len(gauges)})")])
    axis.legend(handles=legend, loc="upper right", fontsize=8, framealpha=.95)
    axis.annotate("N", xy=(.035, .96), xytext=(.035, .87), xycoords="axes fraction",
                  ha="center", fontweight="bold", arrowprops={"arrowstyle": "-|>", "lw": 1.5})
    start, bottom = x1 - 66000, y0 + .065 * (y1 - y0)
    for index, color in enumerate(("#202a30", "white")):
        axis.add_patch(plt.Rectangle((start + index * 25000, bottom), 25000, 1500,
                                     facecolor=color, edgecolor="#202a30", zorder=8))
    for index, label in enumerate(("0", "25", "50 km")):
        axis.text(start + index * 25000, bottom + 3200, label, ha="center",
                  fontsize=8, path_effects=halo, zorder=8)
    axis.text(.99, .012, "WGS 84 / UTM zone 17N (EPSG:32617)", transform=axis.transAxes,
              ha="right", fontsize=8, path_effects=halo)
    axis.set(xlim=(x0, x1), ylim=(y0, y1), xticks=[], yticks=[], xlabel="", ylabel="", aspect="equal")
    publish(figure, "study_area")


def observation_availability(discharge, rainfall, stations):
    ordered = stations.sort_values("name")
    figure, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(11, 14),
                                        gridspec_kw={"height_ratios": [1, 2.4]}, layout="constrained")
    first = mdates.date2num(DATES[0])
    for axis, values, labels, title, color in (
        (top, discharge, [f"{i}  {site}" for i, site in enumerate(discharge, 1)],
         "USGS daily discharge records", "#356880"),
        (bottom, rainfall[ordered.index], [f"{name.title()} ({site})" for site, name in ordered.name.items()],
         "GHCN-Daily rainfall records", "#b95738"),
    ):
        for row, (_, series) in enumerate(values.items()):
            transitions = np.diff(np.r_[0, series.notna().to_numpy(dtype=int), 0])
            starts = np.flatnonzero(transitions == 1)
            stops = np.flatnonzero(transitions == -1)
            axis.broken_barh(list(zip(first + starts, stops - starts)), (row - .34, .68),
                             facecolor=color, linewidth=0)
        for boundary in (VALIDATION[0], TEST[0]):
            axis.axvline(boundary, color="#202a30", ls="--", lw=1)
        axis.set(title=title, yticks=range(len(labels)), yticklabels=labels,
                 ylim=(len(labels) - .35, -.65), xlim=(DATES[0], DATES[-1] + pd.Timedelta(days=1)))
        axis.tick_params(axis="y", length=0, labelsize=8)
    top.set_title(top.get_title(), pad=17)
    for label, period in (("Training", TRAIN), ("Validation", VALIDATION), ("Test", TEST)):
        midpoint = period[0] + (period[-1] - period[0]) / 2
        top.text(midpoint, 1.005, label, transform=top.get_xaxis_transform(),
                 ha="center", fontsize=8)
    bottom.xaxis.set_major_locator(mdates.YearLocator(4))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    bottom.set_xlabel("Year")
    publish(figure, "observation_availability")


def training_correlations(discharge, rain, basin_rain, gauges):
    training = discharge.loc[TRAIN]
    log_discharge = np.log(training.where(training > 0))
    correlation = log_discharge.corr(min_periods=365)
    matrix = correlation.to_numpy()
    off_diagonal = matrix[~np.eye(len(matrix), dtype=bool)]
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 7), layout="constrained",
                                        gridspec_kw={"width_ratios": [3, 2]})
    minimum = np.floor(np.nanmin(off_diagonal) / .05) * .05
    heat = left.imshow(matrix, cmap="Blues", vmin=minimum, vmax=1)
    for row, col in zip(*np.where(~np.eye(len(matrix), dtype=bool)), strict=True):
        value = matrix[row, col]
        left.text(col, row, f"{value:.2f}".lstrip("0"), ha="center", va="center", fontsize=7,
                  color="white" if value > (minimum + 1) / 2 else "#182a38")
    labels = [f"{i:>2}  {site}" for i, site in enumerate(correlation, 1)]
    names = [gauges.at[site, "name"].title().removesuffix(", Va") for site in correlation]
    name_labels = [name if len(name) <= 26 else name[:25].rstrip() + "…" for name in names]
    station_labels = [f"{label}  {name}" for label, name in zip(labels, name_labels, strict=True)]
    left.set(title="Daily log-discharge correlation", xticks=range(len(labels)),
             yticks=range(len(labels)), yticklabels=station_labels)
    left.set_xticklabels(labels, rotation=90, fontsize=8)
    left.tick_params(axis="y", labelsize=8)
    figure.colorbar(heat, ax=left, shrink=.7, label="Pearson r")

    rainfall = pd.DataFrame({"Daymet basin mean": basin_rain.loc[TRAIN],
                             "GHCN morning (outlet IDW)": rain[0].loc[TRAIN, TARGET],
                             "GHCN same-day (outlet IDW)": rain[1].loc[TRAIN, TARGET]})
    by_lag = pd.DataFrame({lag: rainfall.shift(lag).corrwith(log_discharge[TARGET])
                           for lag in range(5)})
    cells = right.imshow(by_lag, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for row, values in enumerate(by_lag.to_numpy()):
        for lag, value in enumerate(values):
            right.text(lag, row, f"{value:.2f}", ha="center", va="center", fontsize=9)
    right.set(title="Rainfall vs. outlet log-discharge", xticks=by_lag.columns,
              xlabel="Rainfall lead (days)", yticks=range(len(by_lag)),
              yticklabels=by_lag.index, box_aspect=.55)
    right.tick_params(axis="y", labelsize=8)
    figure.colorbar(cells, ax=right, shrink=.5, label="Pearson r")
    publish(figure, "training_correlations")
    return correlation, by_lag


def wet_year_hydrograph(outlet, basin_rain):
    annual = basin_rain.loc[TRAIN].groupby(TRAIN.year).agg(["sum", "count"])
    complete = annual.loc[annual["count"] >= 365, "sum"]
    year = int(complete.idxmax())
    rain = basin_rain.loc[str(year)]
    flow = outlet.reindex(rain.index)
    peak = flow.idxmax()
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True,
                                        gridspec_kw={"height_ratios": [1, 2]}, layout="constrained")
    top.bar(rain.index, rain, width=1, color="#588fae")
    top.invert_yaxis()
    top.set(title=f"Cartersville in the wettest complete training year ({year})",
            ylabel="Basin rainfall\n(mm/day)")
    bottom.plot(flow.index, flow, color="#22587a", lw=1.2)
    bottom.axvline(peak, color="#a14136", ls="--", lw=1)
    bottom.annotate(f"{flow.at[peak]:,.0f} m³/s on {peak:%d %b}", (peak, flow.at[peak]),
                    xytext=(7, -18), textcoords="offset points", color="#a14136")
    bottom.set(ylabel="Outlet discharge (m³/s)", xlabel=f"Date in {year}")
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    publish(figure, "wet_year_hydrograph")
    return year, complete.at[year], peak, flow.at[peak]


def regime_composition(counts):
    figure, axis = plt.subplots(figsize=(7.5, 4))
    counts.rename(index={"train": "Training", "val": "Validation", "test": "Test"},
                  columns=str.title).plot.bar(ax=axis, rot=0, color=["#829ba9", "#42849f", "#a65245"])
    axis.set(title="Flow regimes by split", ylabel="Days")
    axis.legend(title="Flow regime")
    publish(figure, "flow_regimes")


def duration_curves(discharge):
    figure, axis = plt.subplots(figsize=(8, 5))
    for site in discharge.columns:
        flow = discharge.loc[TRAIN, site].dropna().sort_values(ascending=False).to_numpy()
        probability = 100 * np.arange(1, len(flow) + 1) / (len(flow) + 1)
        outlet = site == TARGET
        axis.plot(probability, flow, color="#9e243a" if outlet else "#68879a",
                  linewidth=2 if outlet else 0.75, label="Cartersville outlet" if outlet else None)
    axis.set(title="Training flow duration curves", xlabel="Exceedance probability (%)",
             ylabel="Discharge (m³/s)", yscale="log")
    axis.legend()
    publish(figure, "flow_duration")


def window_evidence(discharge, distances):
    training = discharge.loc[TRAIN]
    differences = training.diff()
    outlet = differences[TARGET]
    lags = pd.Index(range(15), name="lead_days")
    correlations = pd.DataFrame({site: [differences[site].shift(lag).corr(outlet) for lag in lags]
                                 for site in training if site != TARGET}, index=lags)
    training_outlet = training[TARGET]
    log_changes = np.log(training_outlet.where(training_outlet > 0)).diff()
    daily_decay = float(np.exp(log_changes[log_changes < 0].median()))
    tau = -1 / np.log(daily_decay)
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    distance = distances.reindex(correlations.columns)
    color_range = Normalize(distance.min(), distance.max())
    palette = plt.get_cmap("viridis")
    for site, values in correlations.items():
        color = palette(color_range(distance.at[site]))
        left.plot(lags, values, linewidth=1.1, color=color, alpha=.85)
        peak_lag = values.idxmax()
        left.scatter(peak_lag, values.at[peak_lag], color=color, s=18,
                     edgecolor="#202a30", linewidth=.35, zorder=3)
    left.axhline(0, linewidth=.6, color="#68757e")
    figure.colorbar(plt.cm.ScalarMappable(norm=color_range, cmap=palette), ax=left,
                    label="Stream distance (km)")
    left.axvline(7, linestyle="--", color="#9e243a", label="Oldest input (8-day window)")
    left.set(title="Upstream lead and outlet response", xlabel="Upstream lead (days)",
             ylabel="Correlation of daily discharge changes")
    left.legend()
    right.plot(lags, daily_decay ** lags * 100, color="#22587a")
    right.axvline(tau, linestyle=":", color="#85673d", label=f"E-folding time: {tau:.1f} days")
    right.axvline(7, linestyle="--", color="#9e243a", label="Oldest input")
    right.set(title="Median daily recession", xlabel="Elapsed days", ylabel="Remaining discharge (%)")
    right.legend()
    publish(figure, "window_evidence")
    peaks = pd.DataFrame({"peak_lead_days": correlations.idxmax(),
                          "peak_r": correlations.max(), "r_at_4_days": correlations.loc[4],
                          "r_at_7_days": correlations.loc[7]})
    return peaks, pd.Series({"decay_factor": daily_decay, "e_folding_days": tau,
                             "fraction_after_7_days": daily_decay ** 7})
