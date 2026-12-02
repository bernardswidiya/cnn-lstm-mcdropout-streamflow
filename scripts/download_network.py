"""Acquire basin boundaries, mapped reaches and elevation grids."""
import json

import pandas as pd
import rasterio

from common import download, publish_csv, seed, valid
from src.data import ROOT, TARGET, basins, discharge, discharge_selection

NLDI = "https://api.water.usgs.gov/nldi/linked-data/nwissite"


def check_features(path):
    features = json.loads(path.read_text())["features"]
    assert features and all(feature["geometry"] for feature in features)


def check_reaches(path):
    table = pd.read_csv(path)
    assert len(table) and {"comid", "pathlength", "lengthkm", "streamorde"} <= set(table)


def check_raster(path):
    with rasterio.open(path) as raster:
        assert raster.count == 1 and raster.crs and raster.width > 1 and raster.height > 1
        assert raster.read(1, masked=True).count() > 0


def main():
    outlet = f"{NLDI}/USGS-{TARGET}"
    name = f"nldi_upstream_{TARGET}.json"
    download(seed(f"network/upstream_sites_{TARGET}.json", f"network/{name}", check_features),
             f"{outlet}/navigation/UT/nwissite?f=json&distance=300", check_features)
    download(seed("network/upstream_flowlines.json", f"network/peta/ut_{TARGET}.json", check_features),
                        f"{outlet}/navigation/UT/flowlines?distance=600", check_features)
    attrs = seed("network/nhdplus_attributes.csv", "network/peta/nhdplus_vaa_james.csv", check_reaches)
    if not valid(attrs, check_reaches):
        import pynhd

        features = json.loads(attrs.with_name("upstream_flowlines.json").read_text())["features"]
        reaches = {int(feature["properties"]["nhdplus_comid"]) for feature in features}
        table = pynhd.nhdplus_vaa(attrs.with_name("national_vaa.parquet"))
        publish_csv(table.loc[table["comid"].isin(reaches)], attrs, index=False)

    _, chosen = discharge_selection(discharge()[0])
    for site in chosen:
        name = f"network/basin/{site}.json"
        download(seed(name, name, check_features),
                 f"{NLDI}/USGS-{site}/basin?simplified=false", check_features)
    for site in chosen:
        path = seed(f"dem/{site}.tif", f"spatial/dem/{site}.tif", check_raster)
        if not valid(path, check_raster):
            import py3dep

            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(f"{site}.tmp.tif")
            dem = py3dep.get_dem(basins([site]).iloc[0], 90, crs=4326)
            dem.rio.to_raster(temp, compress="deflate")
            check_raster(temp)
            temp.replace(path)
    download_map_background()


def download_map_background():
    candidates = (ROOT / "scripts/rainfall_candidates.txt").read_text().splitlines()
    latitudes = [float(row[12:20]) for row in candidates]
    longitudes = [float(row[21:30]) for row in candidates]
    west, south, east, north = basins([TARGET]).total_bounds
    bounds = (min(west, min(longitudes)) - .2, min(south, min(latitudes)) - .2,
              max(east, max(longitudes)) + .2, max(north, max(latitudes)) + .2)
    rivers = seed("network/map_flowlines.json", "network/peta/nhdplus_flowline_kotak_peta_v2.json",
                  check_features)
    if not valid(rivers, check_features):
        import pynhd

        lines = pynhd.WaterData("nhdflowline_network").bybox(bounds)
        temp = rivers.with_suffix(".tmp")
        lines.loc[lines["streamorde"] >= 3, ["comid", "streamorde", "geometry"]].to_crs(4326).to_file(
            temp, driver="GeoJSON")
        check_features(temp)
        temp.replace(rivers)

    relief = seed("dem/map_background.tif", "spatial/dem/kotak_peta_v2_150m.tif", check_raster)
    if not valid(relief, check_raster):
        import py3dep

        temp = relief.with_suffix(".tmp.tif")
        py3dep.get_dem(bounds, 150, crs=4326).rio.to_raster(temp, compress="deflate")
        check_raster(temp)
        temp.replace(relief)


if __name__ == "__main__":
    main()
