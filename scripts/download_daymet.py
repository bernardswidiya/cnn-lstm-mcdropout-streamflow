"""Acquire and aggregate Daymet v4 R1 and calendar supplements from gridMET."""
from functools import partial
from calendar import isleap

import numpy as np
import pandas as pd
import rioxarray  # Registers the xarray raster accessor.
import xarray as xr
from pyproj import CRS
from rasterio.features import geometry_mask

from common import download, publish_csv, seed, valid
from src.data import DAYMET_DATES, LEAP_ENDS, RAW, basins, discharge, discharge_selection

DAYMET = ("https://opendap.earthdata.nasa.gov/collections/C2532426483-ORNL_CLOUD/granules/"
          "Daymet_Daily_V4R1.daymet_v4_daily_na_{variable}_{year}.nc.dap.nc4")
GRIDMET = "https://thredds.northwestknowledge.net/thredds/ncss/grid/agg_met_{variable}_1979_CurrentYear_CONUS.nc"
VARIABLES = ("prcp", "tmax", "tmin")
GRID_VARIABLES = {"pr": "precipitation_amount", "tmmx": "daily_maximum_temperature", "tmmn": "daily_minimum_temperature"}


def check_series(path, dates):
    table = pd.read_csv(path, parse_dates=["time"])
    assert pd.DatetimeIndex(table["time"].dt.normalize()).equals(dates)
    assert np.isfinite(table[list(VARIABLES)]).all().all()


def check_table(path, selected, dates, variables):
    table = pd.read_csv(path, dtype={"pos": str}, parse_dates=["time"])
    table["time"] = table["time"].dt.normalize()
    expected = pd.MultiIndex.from_product([dates, selected], names=["time", "pos"])
    actual = table.set_index(["time", "pos"])[list(variables)]
    actual = actual.loc[actual.index.get_level_values("pos").isin(selected)]
    assert actual.index.is_unique and actual.index.sort_values().equals(expected.sort_values())
    assert np.isfinite(actual).all().all()


def check_netcdf(path, variable):
    with xr.open_dataset(path, engine="netcdf4") as dataset:
        assert variable in dataset and dataset[variable].size > 0


def polygon_mean(data, polygons):
    result = {}
    projected = polygons.to_crs(data.rio.crs)
    shape = (data.sizes[data.rio.y_dim], data.sizes[data.rio.x_dim])
    for site, geometry in projected.items():
        include = ~geometry_mask([geometry], shape, data.rio.transform())
        if not include.any():
            include = ~geometry_mask([geometry], shape, data.rio.transform(), all_touched=True)
        result[site] = np.nanmean(data.values[:, include], axis=1)
    return pd.DataFrame(result, index=pd.DatetimeIndex(data["time"].values, name="time"))


def daymet_grid_window(polygons):
    grids = RAW / "daymet/grids"
    url = DAYMET.format(variable="prcp", year=2000)
    grid = grids / "coordinates.nc"
    download(grid, url, partial(check_netcdf, variable="lambert_conformal_conic"),
             params={"dap4.ce": "/x;/y;/lambert_conformal_conic"}, earthdata=True)
    with xr.open_dataset(grid) as dataset:
        crs = CRS.from_cf(dataset["lambert_conformal_conic"].attrs)
        west, south, east, north = polygons.to_crs(crs).total_bounds
        x, y = dataset["x"].values, dataset["y"].values
    xs = np.flatnonzero((x >= west - 3000) & (x <= east + 3000))
    ys = np.flatnonzero((y >= south - 3000) & (y <= north + 3000))
    x_slice, y_slice = f"[{xs[0]}:1:{xs[-1]}]", f"[{ys[0]}:1:{ys[-1]}]"

    return crs, x_slice, y_slice


def daymet_example_grid(polygons):
    """Reuse a local precipitation grid or obtain one day for inspection."""
    grids = RAW / "daymet/grids"
    shared = RAW.parents[2] / "cnn-lstm-mcdropout-streamflow/data/raw/grid/daymet/prcp_2000.nc"
    example = grids / "example_prcp.nc"
    check = partial(check_netcdf, variable="prcp")
    for path in (example, *sorted(grids.glob("[0-9]*_prcp.nc")), shared):
        if valid(path, check):
            return path

    _, x_slice, y_slice = daymet_grid_window(polygons)
    constraint = (f"/prcp[0:1:0]{y_slice}{x_slice};/x{x_slice};/y{y_slice};"
                  "/time[0:1:0];/lambert_conformal_conic")
    download(example, DAYMET.format(variable="prcp", year=2000), check,
             params={"dap4.ce": constraint}, earthdata=True)
    return example


def daymet_series(selected, polygons):
    def check_previous(path):
        check_table(path, selected, pd.DatetimeIndex(["1999-12-31"]), VARIABLES)

    check_daily = partial(check_series, dates=DAYMET_DATES)
    targets = {site: seed(f"daymet/daymet_{site}.csv", f"iklim/daymet_{site}.csv", check_daily)
               for site in selected}
    previous = seed("daymet/daymet_19991231.csv", "iklim/daymet_19991231.csv", check_previous)
    missing = [site for site, path in targets.items() if not valid(path, check_daily)]
    need_previous = not valid(previous, check_previous)
    if not missing and not need_previous:
        return

    grids = RAW / "daymet/grids"
    crs, x_slice, y_slice = daymet_grid_window(polygons)

    def fetch_year(year, first):
        time_slice = f"[{first}:1:364]"
        means = {}
        for variable in VARIABLES:
            path = grids / f"{year}_{variable}.nc"
            constraint = f"/{variable}{time_slice}{y_slice}{x_slice};/x{x_slice};/y{y_slice};/time{time_slice}"
            download(path, DAYMET.format(variable=variable, year=year),
                     partial(check_netcdf, variable=variable),
                     params={"dap4.ce": constraint}, earthdata=True)
            with xr.open_dataset(path) as dataset:
                data = dataset[variable].transpose("time", "y", "x").rio.write_crs(crs)
                means[variable] = polygon_mean(data, polygons)
        return means

    if missing:
        years = [fetch_year(year, 0) for year in range(2000, 2025)]
        for site in missing:
            frame = pd.DataFrame({variable: pd.concat([item[variable][site] for item in years])
                                  for variable in VARIABLES})
            publish_csv(frame, targets[site], float_format="%.3f")
            check_daily(targets[site])
    if need_previous:
        means = fetch_year(1999, 364)
        frame = pd.DataFrame({variable: means[variable].stack() for variable in VARIABLES})
        frame.index.names = ["time", "pos"]
        publish_csv(frame, previous, float_format="%.3f")
        check_previous(previous)


def gridmet_supplement(selected, polygons):
    def check(path):
        check_table(path, selected, LEAP_ENDS, GRID_VARIABLES)

    target = seed("daymet/gridmet_leap_days.csv", "iklim/gridmet_isi_kabisat.csv", check)
    if valid(target, check):
        return
    west, south, east, north = polygons.total_bounds
    slices = []
    for date in LEAP_ENDS:
        assert isleap(date.year)
        means = {}
        for variable, long_name in GRID_VARIABLES.items():
            path = RAW / "daymet/gridmet" / f"{date:%Y%m%d}_{variable}.nc"
            params = {"var": long_name, "north": north + 0.05, "south": south - 0.05,
                      "west": west - 0.05, "east": east + 0.05, "disableProjSubset": "on",
                      "time": f"{date:%F}T00:00:00Z", "addLatLon": "true", "accept": "netcdf"}
            download(path, GRIDMET.format(variable=variable),
                     partial(check_netcdf, variable=long_name), params=params)
            with xr.open_dataset(path) as dataset:
                data = (dataset[long_name].rename(day="time").transpose("time", "lat", "lon")
                        .rio.set_spatial_dims(x_dim="lon", y_dim="lat").rio.write_crs(4326))
                means[variable] = polygon_mean(data, polygons).stack()
        slices.append(pd.DataFrame(means))
    frame = pd.concat(slices)
    frame.index.names = ["time", "pos"]
    publish_csv(frame, target, float_format="%.3f")
    check(target)


def main():
    _, selected = discharge_selection(discharge()[0])
    polygons = basins(selected)
    daymet_series(selected, polygons)
    gridmet_supplement(selected, polygons)


if __name__ == "__main__":
    main()
