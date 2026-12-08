"""Study calendar, raw inputs and shared geospatial readers."""
import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
# Tensor folder read by modeling code; PROCESSED_DIR overrides the default.
PROCESSED = ROOT / "data" / os.environ.get("PROCESSED_DIR", "processed")
# Output folders of the modeling code; RESULTS_DIR and MODELS_DIR override the defaults.
RESULTS = ROOT / os.environ.get("RESULTS_DIR", "results")
MODELS = ROOT / os.environ.get("MODELS_DIR", "models")
TARGET = "02035000"
DATES = pd.date_range("2000-01-01", "2024-12-31", name="date")
TRAIN = DATES[DATES <= "2017-07-01"]
VALIDATION = DATES[(DATES > TRAIN[-1]) & (DATES <= "2021-04-01")]
TEST = DATES[DATES > VALIDATION[-1]]
CANDIDATES = tuple((ROOT / "scripts/discharge_sites.txt").read_text().split())
DAYMET_DATES = DATES[~((DATES.month == 12) & (DATES.day == 31) & DATES.is_leap_year)]
LEAP_ENDS = DATES.difference(DAYMET_DATES)
FOLDERS = {"USGS": ("discharge", "sites"), "NLDI, NHDPlus and 3DEP": ("network", "dem"),
           "GAGES-II": ("gagesii",), "GHCN-Daily": ("ghcn",),
           "Daymet and gridMET": ("daymet",), "NLDAS-2": ("nldas",)}


def read_rdb(path):
    rows = [line.split("\t") for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    header = rows[0]
    return pd.DataFrame([row for row in rows[2:] if row != header
                         and len(row) == len(header) and not row[0].endswith("s")], columns=header)


def daily_discharge(path):
    table = read_rdb(path)
    value_field = next(column for column in table if column.endswith("_00060_00003"))
    table.index = pd.DatetimeIndex(pd.to_datetime(table["datetime"]), name="date")
    table = table.loc[~table.index.duplicated()]
    assert table["site_no"].eq(path.stem.removeprefix("dv_")).all()
    return pd.to_numeric(table[value_field], errors="coerce"), table[value_field + "_cd"]


def discharge():
    daily = {site: daily_discharge(RAW / "discharge" / f"dv_{site}.rdb") for site in CANDIDATES}
    values = pd.DataFrame({site: pair[0] for site, pair in daily.items()}).reindex(DATES)
    quality = pd.DataFrame({site: pair[1] for site, pair in daily.items()}).reindex(DATES)
    return values.where(values.ge(0)) * 0.0283168466, quality, values


def sites():
    table = read_rdb(RAW / "sites/site_info.rdb").drop_duplicates("site_no").set_index("site_no")
    return pd.DataFrame({
        "name": table["station_nm"], "latitude": pd.to_numeric(table["dec_lat_va"]),
        "longitude": pd.to_numeric(table["dec_long_va"]),
        "drainage_area_km2": pd.to_numeric(table["drain_area_va"], errors="coerce") * 2.58999,
    }).loc[list(CANDIDATES)]


def basins(site_ids):
    paths = (RAW / "network/basin" / f"{site}.json" for site in site_ids)
    return gpd.GeoSeries([gpd.read_file(path).geometry.union_all() for path in paths],
                         index=list(site_ids), crs=4326)


def stream_distances():
    document = json.loads((RAW / f"network/upstream_sites_{TARGET}.json").read_text())
    features = {feature["properties"]["identifier"].removeprefix("USGS-"): feature["properties"]
                for feature in document["features"]}
    reaches = pd.read_csv(RAW / "network/nhdplus_attributes.csv").set_index("comid")
    points = {}
    for site in (site for site in CANDIDATES if site in features):
        feature = features[site]
        reach = reaches.loc[int(feature["comid"])]
        points[site] = reach["pathlength"] + reach["lengthkm"] * float(feature["measure"]) / 100
    return pd.Series(points, name="stream_distance_km").sub(points[TARGET])


def discharge_selection(values):
    training = values.loc[TRAIN]
    table = sites().join(stream_distances())
    table["first_training_observation"] = training.apply(pd.Series.first_valid_index)
    table["training_days_available"] = training.count()
    table["training_coverage_pct"] = training.notna().mean() * 100
    table["selected"] = table["first_training_observation"].eq(TRAIN[0])
    selected = table.loc[table["selected"]].sort_values("stream_distance_km", ascending=False)
    assert len(selected) == 17 and selected.index[-1] == TARGET
    assert selected["stream_distance_km"].notna().all()
    return table, selected.index.to_list()


def snapshot_times(dates=DATES):
    return (dates + pd.Timedelta(days=1)).tz_localize("America/New_York").tz_convert("UTC")


def inventory():
    periods = {"USGS": "2000–2024", "NLDI, NHDPlus and 3DEP": "Spatial",
               "GAGES-II": "2011 release", "GHCN-Daily": "2000–2024 (study window)",
               "Daymet and gridMET": "1999-12-31–2024", "NLDAS-2": "2000–2024 (local days)"}
    rows = []
    for source, folders in FOLDERS.items():
        files = [file for folder in folders for file in (RAW / folder).rglob("*")
                 if file.is_file() and file.suffix not in (".part", ".tmp")]
        rows.append((source, periods[source], len(files), sum(f.stat().st_size for f in files)))
    return pd.DataFrame(rows, columns=["source", "coverage_requested", "files", "bytes"])
