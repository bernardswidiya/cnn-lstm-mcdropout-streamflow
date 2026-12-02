"""Acquire the frozen station candidate pool from NOAA GHCN-Daily."""
from common import download, seed
from src.data import ROOT

GHCN = "https://www.ncei.noaa.gov/pub/data/ghcn/daily"


def candidates():
    return [line[:11] for line in (ROOT / "scripts/rainfall_candidates.txt").read_text().splitlines()]


def main():
    for station in candidates():
        def check(path):
            with path.open() as stream:
                assert any(line.startswith(station) and line[17:21] == "PRCP"
                           and len(line.rstrip("\n")) >= 269 for line in stream)

        download(seed(f"ghcn/{station}.dly", f"hujan/dly/{station}.dly", check),
                 f"{GHCN}/all/{station}.dly", check)


if __name__ == "__main__":
    main()
