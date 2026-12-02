"""Acquire NWIS daily mean discharge and station metadata."""
from common import download, seed
from src.data import CANDIDATES, DATES, read_rdb

NWIS = "https://waterservices.usgs.gov/nwis"


def check_daily(path, site):
    table = read_rdb(path)
    assert len(table) and table["site_no"].eq(site).all()
    assert table["datetime"].between(str(DATES[0].date()), str(DATES[-1].date())).all()
    assert any(column.endswith("_00060_00003") for column in table)
    assert "2024-12-31" in path.read_text() or site != "02035000"


def main():
    for site in CANDIDATES:
        def check(path):
            check_daily(path, site)

        name = f"discharge/dv_{site}.rdb"
        download(seed(name, name, check), f"{NWIS}/dv/", check,
                 params={"format": "rdb", "sites": site, "parameterCd": "00060",
                         "statCd": "00003", "startDT": str(DATES[0].date()),
                         "endDT": str(DATES[-1].date()), "siteStatus": "all"})
    def check_sites(path):
        assert set(CANDIDATES) <= set(read_rdb(path)["site_no"])

    name = "sites/site_info.rdb"
    download(seed(name, name, check_sites), f"{NWIS}/site/", check_sites,
             params={"format": "rdb", "sites": ",".join(CANDIDATES),
                     "siteOutput": "expanded", "siteStatus": "all"})


if __name__ == "__main__":
    main()
