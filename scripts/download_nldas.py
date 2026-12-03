"""Acquire six concurrent NLDAS-2 Noah subsets at local midnight."""
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from threading import Lock

from affine import Affine
from netCDF4 import Dataset
import numpy as np
import pandas as pd
import shapely

from common import download, publish_csv, seed
from src.data import DATES, RAW, basins, discharge, discharge_selection, snapshot_times

PRODUCT = ("https://opendap.earthdata.nasa.gov/collections/C2069246977-GES_DISC/granules/"
           "NLDAS_NOAH0125_H.2.0%3ANLDAS_NOAH0125_H.A{time:%Y%m%d.%H}00.020.nc.dap.nc4")
VARIABLES = ("SoilM_0_10cm", "SoilM_0_100cm")
CHANNELS = ("soil_moisture_0_10cm", "soil_moisture_0_100cm")


def intersection_weights(polygons, affine, shape):
    inverse = ~affine
    weights = []
    for polygon in polygons:
        west, south, east, north = polygon.bounds
        corners = np.array([inverse * (x, y) for x in (west, east) for y in (south, north)])
        col_min, row_min = np.floor(corners.min(axis=0)).astype(int)
        col_max, row_max = np.ceil(corners.max(axis=0)).astype(int)
        rows, cols = np.mgrid[max(row_min, 0):min(row_max, shape[0]),
                              max(col_min, 0):min(col_max, shape[1])]
        rows, cols = rows.ravel(), cols.ravel()
        x0, y0 = affine * (cols, rows)
        x1, y1 = affine * (cols + 1, rows + 1)
        cells = shapely.box(np.minimum(x0, x1), np.minimum(y0, y1),
                            np.maximum(x0, x1), np.maximum(y0, y1))
        area = shapely.area(shapely.intersection(polygon, cells))
        include = area > 0
        assert include.any()
        weights.append((rows[include], cols[include], area[include] / area.sum()))
    return weights


def coordinates(path):
    with Dataset(path) as dataset:
        lat, lon = (np.asarray(dataset[name][:]) for name in ("lat", "lon"))
    assert lat.ndim == lon.ndim == 1 and len(lat) > 2 and len(lon) > 2
    return lat, lon


def basin_crop(lat, lon, polygons):
    west, south, east, north = shapely.union_all(polygons).bounds
    rows = np.flatnonzero((lat >= south - .125) & (lat <= north + .125))
    cols = np.flatnonzero((lon >= west - .125) & (lon <= east + .125))
    dx, dy = lon[1] - lon[0], lat[1] - lat[0]
    affine = Affine(dx, 0, lon[cols[0]] - dx / 2, 0, dy, lat[rows[0]] - dy / 2)
    return rows, cols, affine


def main(dates=DATES, output=None):
    _, selected = discharge_selection(discharge()[0])
    times = snapshot_times(dates)
    polygons = [shapely.make_valid(polygon) for polygon in basins(selected)]
    folder = RAW / "nldas"
    grid = seed("nldas/grid.nc", "nldas/grid.nc", coordinates)
    download(grid, PRODUCT.format(time=times[0]), coordinates, params={"dap4.ce": "/lat;/lon"},
             earthdata=True)
    lat, lon = coordinates(grid)
    rows, cols, affine = basin_crop(lat, lon, polygons)
    shape = (len(rows), len(cols))
    weights = intersection_weights(polygons, affine, shape)
    crop = f"[0:0][{rows[0]}:{rows[-1]}][{cols[0]}:{cols[-1]}]"
    constraint = ";".join(f"/{variable}{crop}" for variable in VARIABLES)
    lock = Lock()

    def aggregate(path, time):
        results = []
        with lock, Dataset(path) as dataset:
            granule = f"NLDAS_NOAH0125_H.A{time:%Y%m%d.%H}00.020.nc"
            assert granule in getattr(dataset, "history", ""), "NLDAS subset timestamp does not match local midnight"
            for variable in VARIABLES:
                grid_values = np.ma.asarray(dataset[variable][0], dtype=float).filled(np.nan)
                assert grid_values.shape == shape
                grid_values[(grid_values < 0) | (grid_values >= 1e10)] = np.nan
                results.extend(np.dot(grid_values[row, col], weight) for row, col, weight in weights)
        array = np.asarray(results)
        assert np.isfinite(array).all()
        return array

    def fetch(time):
        def check(path):
            return aggregate(path, time)

        name = f"{time:%Y%m%dT%H}Z.nc"
        old = f"soil10_soil100_{time:%Y%m%d}.nc"
        path = seed(f"nldas/subsets/{name}", f"nldas/{old}", check)
        download(path, PRODUCT.format(time=time), check,
                 params={"dap4.ce": constraint}, earthdata=True)
        return check(path)

    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(fetch, time) for time in times]
        _, pending = wait(jobs, return_when=FIRST_EXCEPTION)
        for job in pending:
            job.cancel()
        values = [job.result() for job in jobs]
    columns = [f"{channel}_{site}" for channel in CHANNELS for site in selected]
    publish_csv(pd.DataFrame(values, index=dates, columns=columns), output or folder / "daily.csv")


if __name__ == "__main__":
    main()
