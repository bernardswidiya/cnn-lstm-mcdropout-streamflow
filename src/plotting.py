"""English-language figures and training-only hydrologic diagnostics."""
import geopandas as gpd
import matplotlib.dates as mdates
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap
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


def frame_graticule(axis, bounds, step=1.0):
    """Label whole-degree longitudes and latitudes where they cross the map frame (UTM 17N)."""
    from pyproj import Transformer

    to_geo = Transformer.from_crs(32617, 4326, always_xy=True)
    x0, y0, x1, y1 = bounds
    xs = np.linspace(x0, x1, 2000)
    lons = to_geo.transform(xs, np.full_like(xs, y0))[0]
    ticks = np.arange(np.ceil(lons.min() / step) * step, lons.max(), step)
    axis.set_xticks(np.interp(ticks, lons, xs), [f"{abs(v):.0f}°W" for v in ticks])
    ys = np.linspace(y0, y1, 2000)
    lats = to_geo.transform(np.full_like(ys, x0), ys)[1]
    ticks = np.arange(np.ceil(lats.min() / step) * step, lats.max(), step)
    axis.set_yticks(np.interp(ticks, lats, ys), [f"{v:.0f}°N" for v in ticks])
    axis.tick_params(length=2.5, labelsize=6.5)


def study_map(gauges, stations):
    from .figure_style import BLUE, DARK_BLUE, GREY, RED, WIDTH_DOUBLE, apply_style, save_figure

    apply_style()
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

    figure, axis = plt.subplots(figsize=(WIDTH_DOUBLE, WIDTH_DOUBLE * (y1 - y0) / (x1 - x0)))
    relief = LinearSegmentedColormap.from_list("terrain_relief", ["#BDBDBD", "#FFFFFF"])
    axis.imshow(np.where(np.isfinite(elevation), shade, np.nan), cmap=relief, vmin=0, vmax=1,
                extent=(west, east, south, north), interpolation="bilinear")
    widths = {3: 0.35, 4: 0.6, 5: 0.95, 6: 1.5}
    frame = "#4D4D4D"
    outside.to_crs(32617).plot(ax=axis, color="#B0B7BC", alpha=.7,
                              linewidth=outside.streamorde.clip(3, 6).map(widths) * .75, zorder=1)
    basin.plot(ax=axis, facecolor="#F7FBFF", alpha=.85, edgecolor="none", zorder=2)
    basin.boundary.plot(ax=axis, color=DARK_BLUE, linewidth=0.9, zorder=4)
    legend = [Patch(facecolor="#F7FBFF", edgecolor=DARK_BLUE, label="Upper James River basin")]
    for order, reaches in lines.groupby("streamorde"):
        width = widths[int(order)]
        reaches.plot(ax=axis, color=BLUE, linewidth=width, zorder=3)
        legend.append(Line2D([], [], color=BLUE, lw=width, label=f"Stream order {int(order)}"))

    rain_points.plot(ax=axis, marker="o", markersize=10, facecolor="white",
                     edgecolor=RED, linewidth=0.8, zorder=5)
    gauge_points.plot(ax=axis, marker="^", markersize=22, color=DARK_BLUE, edgecolor="white",
                      linewidth=0.4, zorder=6)
    halo = [effects.withStroke(linewidth=1.6, foreground="white")]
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
                  color=BLUE, fontstyle="italic", fontsize=5.5, path_effects=halo, zorder=4)
    offsets = {"02027500": (-11, 2), "02027000": (4, 4), "02030000": (-2, 12),
               "02029000": (-11, -13), "02031000": (-11, 2)}
    for number, (site, point) in enumerate(gauge_points.items(), start=1):
        label = f"{number} Cartersville (outlet)" if site == TARGET else str(number)
        leader = {"arrowprops": {"arrowstyle": "-", "lw": .5, "color": DARK_BLUE}} if site in {
            "02030000", "02029000"} else {}
        axis.annotate(label, (point.x, point.y), xytext=offsets.get(site, (3.5, 2.5)),
                      textcoords="offset points", color=DARK_BLUE, fontsize=6.5,
                      fontweight="bold", path_effects=halo, zorder=7, **leader)
    legend.extend([Line2D([], [], color="#B0B7BC", label="Streams outside the basin"),
                   Line2D([], [], marker="o", ls="", markersize=3.5, markerfacecolor="white",
                          markeredgecolor=RED, label=f"GHCN-Daily rain gauges ({len(stations)})"),
                   Line2D([], [], marker="^", ls="", markersize=4.5, color=DARK_BLUE,
                          label=f"USGS streamgages ({len(gauges)})")])
    axis.legend(handles=legend, loc="upper right", fontsize=6, frameon=True, framealpha=.95,
                edgecolor="#BDBDBD", fancybox=False)
    axis.annotate("N", xy=(.035, .96), xytext=(.035, .88), xycoords="axes fraction",
                  ha="center", fontsize=7, fontweight="bold",
                  arrowprops={"arrowstyle": "-|>", "lw": 1, "color": frame})
    start, bottom = x1 - 66000, y0 + .065 * (y1 - y0)
    for index, color in enumerate((frame, "white")):
        axis.add_patch(plt.Rectangle((start + index * 25000, bottom), 25000, 1500,
                                     facecolor=color, edgecolor=frame, linewidth=0.5, zorder=8))
    for index, label in enumerate(("0", "25", "50 km")):
        axis.text(start + index * 25000, bottom + 3000, label, ha="center",
                  fontsize=6, path_effects=halo, zorder=8)
    axis.text(.99, .012, "WGS 84 / UTM zone 17N (EPSG:32617)", transform=axis.transAxes,
              ha="right", fontsize=5.5, color=frame, path_effects=halo)
    axis.set(xlim=(x0, x1), ylim=(y0, y1), xlabel="", ylabel="", aspect="equal")
    frame_graticule(axis, (x0, y0, x1, y1))
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
    save_figure(figure, "study_area")
    plt.show()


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
