"""Acquire GAGES-II metadata for the study gauges from ScienceBase."""
from io import BytesIO
from zipfile import ZipFile

import pandas as pd

from common import download, publish_csv, seed, valid
from src.data import CANDIDATES

ARCHIVE = ("https://www.sciencebase.gov/catalog/file/get/"
           "631405bbd34e36012efa304a?f=__disk__01%2F0a%2Fd2%2F"
           "010ad2fb628d42c764b81596fda93f0e86be478c")


def check_table(path):
    table = pd.read_csv(path, dtype={"STAID": str})
    assert table["STAID"].is_unique and len(set(CANDIDATES) & set(table["STAID"])) >= 16
    assert {"BasinID__STANAME", "Hydro__BFI_AVE"} <= set(table)


def check_zip(path):
    with ZipFile(path) as archive:
        assert any("conterm" in name and name.endswith(".xlsx") for name in archive.namelist())


def main():
    table = seed("gagesii/attributes.csv", "gagesii/gagesii_atribut.csv", check_table)
    if valid(table, check_table):
        return
    archive_path = table.with_name("basin_characteristics.zip")
    download(archive_path, ARCHIVE, check_zip)
    with ZipFile(archive_path) as archive:
        workbook = next(name for name in archive.namelist() if "conterm" in name and name.endswith(".xlsx"))
        sheets = pd.read_excel(BytesIO(archive.read(workbook)), sheet_name=None)
    frames = []
    for name, sheet in sheets.items():
        column = next((c for c in sheet if str(c).upper() in ("STAID", "GAGE_ID", "SITE_NO")), None)
        if column is None or name in {"X_Region_Names", "Bound_QA"}:
            continue
        sheet[column] = sheet[column].astype(str).str.strip().str.zfill(8)
        frames.append(sheet[sheet[column].isin(CANDIDATES)].set_index(column).add_prefix(name + "__"))
    merged = pd.concat(frames, axis=1).reindex(CANDIDATES)
    merged.index.name = "STAID"
    publish_csv(merged, table)
    check_table(table)


if __name__ == "__main__":
    main()
