"""Acquire NOAA COOP Hourly Precipitation Data (HPD) v2 for three candidate stations."""
import csv
import re

import requests

from common import download, proxy_settings
from src.data import RAW

HPD = "https://www.ncei.noaa.gov/data/coop-hourly-precipitation/v2"
STATIONS = ("USC00443310", "USC00446712", "USC00445595")  # Gathright Dam, Piedmont, Mill Gap
FOLDER = "hpd"


def check_station(path, station):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        first = next(reader)
    assert header[:6] == ["STATION", "NAME", "LATITUDE", "LONGITUDE", "ELEVATION", "DATE"]
    assert "HR00Val" in header and "DlySum" in header and first[0] == station


def check_inventory(path):
    with path.open(newline="") as stream:
        stations = {row[0] for row in csv.reader(stream)}
    assert set(STATIONS) <= stations


def check_readme(path):
    assert "HOURLY PRECIPITATION DATA" in path.read_text(errors="replace")


def latest_inventory():
    listing = requests.get(f"{HPD}/station-inventory/", proxies=proxy_settings(), timeout=(30, 180))
    listing.raise_for_status()
    return sorted(set(re.findall(r"HPD_v02r02_stationinv_c\d{8}\.csv", listing.text)))[-1]


def main():
    folder = RAW / FOLDER
    download(folder / "readme.csv.txt", f"{HPD}/doc/readme.csv.txt", check_readme)
    if not any(path.is_file() for path in folder.glob("HPD_v02r02_stationinv_c*.csv")):
        name = latest_inventory()
        download(folder / name, f"{HPD}/station-inventory/{name}", check_inventory)
    for station in STATIONS:
        def check(path):
            check_station(path, station)

        download(folder / f"{station}.csv", f"{HPD}/access/{station}.csv", check)


if __name__ == "__main__":
    main()
