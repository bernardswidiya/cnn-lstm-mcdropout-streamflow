"""Causal daily features and forecast tensor assembly."""
import calendar
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask

from .data import DATES, PROCESSED, RAW, ROOT, TARGET, TEST, TRAIN, VALIDATION, basins

ACCUMULATION_STATION = "USC00441955"
ACCUMULATION_DATE = "2003-09-22"
SOIL_CHANNELS = ("soil_moisture_0_10cm", "soil_moisture_0_100cm")
STATIC_CHANNELS = ("log_basin_area", "basin_elevation", "basin_slope",
                   "annual_precipitation", "baseflow_index")
CHANNELS = ("discharge", "discharge_fill_flag", "rainfall_morning", "rainfall_same_day",
            "tmax", "tmin", *STATIC_CHANNELS, *SOIL_CHANNELS)


def fill_discharge(observed):
    flags = observed.isna()
    filled = observed.round(4).ffill()
    assert not flags[TARGET].any() and filled.notna().all().all()
    return filled, flags


def rainfall_records(path, dates):
    """Yield daily offsets, raw precipitation amounts and quality flags."""
    with path.open() as stream:
        for line in stream:
            if line[17:21] != "PRCP":
                continue
            year, month = int(line[11:15]), int(line[15:17])
            first = pd.Timestamp(year, month, 1)
            if first > dates[-1]:
                break
            offset = (first - dates[0]).days
            for day in range(max(0, -offset), min(calendar.monthrange(year, month)[1], len(dates) - offset)):
                start = 21 + 8 * day
                amount = int(line[start:start + 5])
                yield offset + day, amount, line[start + 6]


def parse_rainfall(path, dates):
    values = np.full(len(dates), np.nan)
    for offset, amount, flag in rainfall_records(path, dates):
        if amount >= 0 and flag == " ":
            values[offset] = amount / 10
    return values


def rainfall_selection(dates=DATES):
    lines = (ROOT / "scripts/rainfall_candidates.txt").read_text().splitlines()
    catalog = pd.DataFrame([(line[:11], float(line[12:20]), float(line[21:30]), line[41:71].strip())
                            for line in lines], columns=["station", "latitude", "longitude", "name"])
    catalog = catalog.set_index("station").sort_values("longitude")
    rainfall = pd.DataFrame({station: parse_rainfall(RAW / "ghcn" / f"{station}.dly", dates)
                             for station in catalog.index}, index=dates)
    basin = basins([TARGET]).to_crs(5070).iloc[0]
    locations = gpd.GeoSeries(gpd.points_from_xy(catalog.longitude, catalog.latitude),
                              index=catalog.index, crs=4326).to_crs(5070)
    catalog["distance_to_basin_km"] = locations.distance(basin) / 1000
    catalog["training_coverage_pct"] = rainfall.loc[TRAIN].notna().mean().mul(100).round(1)
    catalog["selected"] = (catalog["distance_to_basin_km"].round(1).le(50)
                           & catalog["training_coverage_pct"].ge(95))
    return catalog, rainfall


def distances(left, right):
    lat1, lon1 = np.radians(left[["latitude", "longitude"]].to_numpy()).T[:, :, None]
    lat2, lon2 = np.radians(right[["latitude", "longitude"]].to_numpy()).T[:, None, :]
    haversine = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(haversine))


def rainfall_timing(rainfall, selected):
    training = rainfall.loc[TRAIN, selected.index]
    airport_ids = selected.index[selected.index.str.startswith("USW")]
    separation = pd.DataFrame(distances(selected, selected.loc[airport_ids]),
                              index=selected.index, columns=airport_ids)
    evidence = []
    for station in selected.index:
        if station in airport_ids:
            separation.loc[station, station] = np.nan
        airport = separation.loc[station, airport_ids].idxmin()
        current = training[station].corr(training[airport])
        previous = training[station].corr(training[airport].shift(1))
        evidence.append((airport, current, previous, "morning" if previous > current else "same_day"))
    return pd.DataFrame(evidence, index=selected.index,
                        columns=["reference_airport", "same_date_r", "prior_date_r", "group"])


def rainfall_weights(values, distance, nearest=None):
    """Return station order and unnormalized inverse-distance weights."""
    order = np.argsort(distance, kind="stable")
    values, distance = values[:, order], distance[order]
    observed = np.isfinite(values)
    rank = observed.cumsum(axis=1)
    if nearest is None:
        within = observed & (distance <= 50)
        include = np.where(within.any(axis=1, keepdims=True), within, observed & (rank == 1))
    else:
        include = observed & (rank <= nearest)
    weights = include / np.maximum(distance, 0.1) ** 2
    return order, weights


def interpolate_rainfall(values, distance, nearest=None):
    order, weights = rainfall_weights(values, distance, nearest)
    values = values[:, order]
    weight_total = weights.sum(axis=1)
    assert (weight_total > 0).all(), "A rainfall group has no usable observations on a day"
    return (weights * np.where(np.isfinite(values), values, 0)).sum(axis=1) / weight_total


def rainfall_inputs(rainfall, gauges, stations, timing):
    cleaned = rainfall.loc[:, stations.index].copy()
    cleaned.loc[ACCUMULATION_DATE, ACCUMULATION_STATION] = np.nan
    distance = distances(gauges, stations)
    results = []
    for group, nearest in (("morning", None), ("same_day", 3)):
        members = timing["group"].eq(group)
        values = cleaned.loc[:, members].to_numpy()
        # Recompute weights using only observations available on this row.
        mapped = np.column_stack([interpolate_rainfall(values, row[members], nearest) for row in distance])
        results.append(pd.DataFrame(mapped, index=cleaned.index, columns=gauges.index))
    return results


def daymet_inputs(selected, dates=DATES):
    previous = pd.read_csv(RAW / "daymet/daymet_19991231.csv", dtype={"pos": str}).set_index("pos")
    gridmet = pd.read_csv(RAW / "daymet/gridmet_leap_days.csv", dtype={"pos": str},
                          parse_dates=["time"]).set_index(["pos", "time"])
    by_site = {}
    for site in selected:
        table = pd.read_csv(RAW / "daymet" / f"daymet_{site}.csv", parse_dates=["time"])
        index = table.pop("time").dt.normalize()
        table.index = index
        patch = gridmet.loc[site].rename(columns={"pr": "prcp", "tmmx": "tmax", "tmmn": "tmin"})
        patch[["tmax", "tmin"]] -= 273.15
        assert not table.index.intersection(patch.index).size
        by_site[site] = pd.concat([table, patch]).reindex(dates)

    rainfall, maximum, minimum = (pd.DataFrame({site: by_site[site][name] for site in selected},
                                               index=dates) for name in ("prcp", "tmax", "tmin"))
    shifted = maximum.shift(1)
    shifted.iloc[0] = previous.loc[selected, "tmax"]
    return rainfall, maximum, shifted, minimum


def baseflow_index(discharge):
    def filter_pass(values):
        quick = np.zeros_like(values)
        for i in range(1, len(values)):
            quick[i] = 0.925 * quick[i - 1] + 0.9625 * (values[i] - values[i - 1])
        return np.clip(values - np.maximum(quick, 0), 0, values)

    valid = discharge.notna()
    group = valid.ne(valid.shift()).cumsum()
    base, total = 0.0, 0.0
    for _, segment in discharge[valid].groupby(group[valid]):
        if len(segment) >= 365:
            flow = segment.to_numpy()
            padded = np.pad(flow, 30, mode="reflect")
            result = filter_pass(filter_pass(filter_pass(padded)[::-1])[::-1])
            base += result[30:-30].sum()
            total += flow.sum()
    assert total > 0
    return base / total


def static_inputs(selected, observed, daymet_rainfall):
    polygons = basins(selected).to_crs(5070)
    table = pd.DataFrame(index=polygons.index)
    table["log_basin_area"] = np.log10(polygons.area / 1e6)
    for site, basin in polygons.items():
        with rasterio.open(RAW / "dem" / f"{site}.tif") as raster:
            elevation = raster.read(1, masked=True).astype(float).filled(np.nan)
            geometry = gpd.GeoSeries([basin], crs=5070).to_crs(raster.crs).iloc[0]
            include = ~geometry_mask([geometry], elevation.shape, raster.transform)
            dx, dy = raster.res
        gy, gx = np.gradient(elevation, dy, dx)
        table.at[site, "basin_elevation"] = np.nanmean(elevation[include])
        table.at[site, "basin_slope"] = np.nanmean(np.hypot(gx, gy)[include]) * 1000
    table["annual_precipitation"] = daymet_rainfall.loc[TRAIN].mean() * 365.25
    table["baseflow_index"] = observed.loc[TRAIN].apply(baseflow_index)
    assert np.isfinite(table).all().all()
    return table.loc[:, list(STATIC_CHANNELS)]


def soil_inputs(selected, dates=DATES, path=None):
    path = path if path is not None else RAW / "nldas/daily.csv"
    if not path.is_file():
        raise FileNotFoundError("Run notebook 01 to acquire the complete NLDAS-2 daily series.")
    soil = pd.read_csv(path, index_col=0, parse_dates=True).reindex(dates)
    frames = []
    for name in SOIL_CHANNELS:
        values = soil[[f"{name}_{site}" for site in selected]].set_axis(selected, axis=1)
        assert values.notna().all().all() and values.ge(0).all().all()
        frames.append(values)
    return frames


def transform_rainfall(values):
    """Feng et al. (2020, eq. 11) transform for gamma-like daily precipitation."""
    return np.log10(np.sqrt(values) + 0.1)


def daily_features(discharge, flags, rainfall, tmax, tmin, static, soil):
    stats = {}
    dates = discharge.index
    names = (CHANNELS[0], *CHANNELS[2:6], *SOIL_CHANNELS)
    dynamic = [discharge, *(transform_rainfall(table) for table in rainfall), tmax, tmin, *soil]
    standardized = {}
    for name, table in zip(names, dynamic, strict=True):
        assert table.index.equals(dates) and table.columns.equals(discharge.columns)
        training = table.loc[TRAIN]
        assert training.index.equals(TRAIN)
        mean, std = training.mean(), training.std(ddof=0).replace(0, 1)
        standardized[name] = ((table - mean) / std).to_numpy()
        stats[name] = {"mean": mean.to_dict(), "std": std.to_dict()}
    standardized["discharge_fill_flag"] = flags.to_numpy()
    mean, std = static.mean(), static.std(ddof=0).replace(0, 1)
    assert list(static.index) == list(discharge.columns)
    for name in STATIC_CHANNELS:
        standardized[name] = np.broadcast_to(((static[name] - mean[name]) / std[name]).to_numpy(),
                                               discharge.shape)
    stats["static"] = {"mean": mean.to_dict(), "std": std.to_dict()}
    features = np.stack([standardized[name] for name in CHANNELS], axis=-1).astype(np.float32)
    assert features.shape == (len(dates), 17, 13) and np.isfinite(features).all()
    return features, stats


def samples(daily, dates, selected, horizon, split):
    targets = np.flatnonzero(dates.isin(split))
    targets = targets[targets >= 7 + horizon]
    inputs = targets[:, None] - horizon + np.arange(-7, 1)
    x = daily[inputs]
    y = daily[targets, selected.index(TARGET), 0]
    assert x.shape == (len(targets), 8, 17, 13)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.all(inputs[:, -1] == targets - horizon)
    assert (dates.to_numpy()[inputs] < dates[targets].to_numpy()[:, None]).all()
    assert dates[targets].isin(split).all()
    return x, y, dates[targets].to_numpy(), dates.to_numpy()[inputs]


def save_split(daily, dates, selected, horizon, name, split, directory=PROCESSED):
    x, y, targets, inputs = samples(daily, dates, selected, horizon, split)
    path = directory / f"{name}_h{horizon}.npz"
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, X=x, y=y, target_dates=targets, input_dates=inputs,
                        sites=selected, channels=CHANNELS)
    temp.replace(path)


def save_tensors(daily, selected, stats, directory=PROCESSED):
    directory.mkdir(parents=True, exist_ok=True)
    splits = {"train": TRAIN, "val": VALIDATION, "test": TEST}
    for horizon in (1, 2, 3):
        for name, split in splits.items():
            save_split(daily, DATES, selected, horizon, name, split, directory)
    metadata = {"stations": selected, "channels": CHANNELS, "window_days": 8,
                "horizons_days": [1, 2, 3], "target_station": TARGET,
                "scaling_training_dates": [str(TRAIN[0].date()), str(TRAIN[-1].date())],
                "splits": {name: [str(dates[0].date()), str(dates[-1].date())]
                           for name, dates in splits.items()}, "scaling": stats}
    path = directory / "metadata.json"
    metadata = json.loads(json.dumps(metadata, allow_nan=False))
    if path.is_file() and close_metadata(json.loads(path.read_text()), metadata):
        return  # keep the existing file; differences are floating-point rounding only
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def close_metadata(old, new, rtol=1e-12):
    """True when two JSON trees match, with numbers equal within a relative tolerance."""
    if isinstance(old, dict) and isinstance(new, dict):
        return old.keys() == new.keys() and all(close_metadata(old[key], new[key], rtol) for key in old)
    if isinstance(old, list) and isinstance(new, list):
        return len(old) == len(new) and all(close_metadata(a, b, rtol) for a, b in zip(old, new))
    if isinstance(old, (int, float)) and isinstance(new, (int, float)) and not isinstance(old, bool):
        return bool(np.isclose(old, new, rtol=rtol, atol=0))
    return old == new


def hpd_complete_days(path, dates):
    """Days on which all 24 hourly HPD v2 values are valid with empty measurement and quality flags."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    complete = np.ones(len(table), dtype=bool)
    for hour in range(24):
        value = pd.to_numeric(table[f"HR{hour:02d}Val"], errors="coerce")
        complete &= (value.notna() & value.ne(-9999)
                     & table[f"HR{hour:02d}MF"].str.strip().eq("")
                     & table[f"HR{hour:02d}QF"].str.strip().eq("")).to_numpy()
    days = pd.Series(complete, index=pd.DatetimeIndex(pd.to_datetime(table["DATE"]), name="date"))
    return days.groupby(level=0).any().reindex(dates, fill_value=False)
