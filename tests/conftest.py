"""A tiny synthetic copy of the raw file, so tests (and CI) run in seconds without the 45 MB download.

It deliberately contains every kind of dirty row the real file has, so each cleaning rule is exercised.
"""
import pandas as pd
import pytest

from analyst.etl.clean import clean
from analyst.etl.load import load


def make_raw() -> pd.DataFrame:
    rows = [
        # Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country
        ("500001", "85123A", "WHITE HANGING HEART ", 6, "2010-01-04 10:00", 2.55, 13085.0, "United Kingdom"),
        ("500001", "22423", "REGENCY CAKESTAND", 2, "2010-01-04 10:00", 12.75, 13085.0, "United Kingdom"),
        ("500001", "22423", "REGENCY CAKESTAND", 2, "2010-01-04 10:00", 12.75, 13085.0, "United Kingdom"),  # dup
        ("500002", "85123A", "WHITE HANGING HEART", 12, "2010-02-10 11:30", 2.55, 12345.0, "France"),
        ("500002", "POST", "POSTAGE", 1, "2010-02-10 11:30", 18.0, 12345.0, "France"),                   # fee
        ("500003", "22423", "REGENCY CAKESTAND", 4, "2011-03-15 09:00", 12.75, None, "EIRE"),            # guest
        ("500004", "84879", "ASSORTED BIRD ORNAMENT", 32, "2011-03-20 14:00", 1.69, 13085.0, "United Kingdom"),
        ("C500005", "22423", "REGENCY CAKESTAND", -1, "2011-03-21 09:00", 12.75, 13085.0, "United Kingdom"),  # return
        ("C500006", "99999", "OLD PRODUCT", -1, "2011-03-22 09:00", 5.00, 13085.0, "United Kingdom"),     # orphan return
        ("500007", "84879", "ASSORTED BIRD ORNAMENT", -10, "2011-04-01 09:00", 0.0, None, "United Kingdom"),  # write-off
        ("A500008", "B", "Adjust bad debt", 1, "2011-04-02 09:00", 100.0, None, "United Kingdom"),       # bad debt
        ("500009", "84879", "ASSORTED BIRD ORNAMENT", 8, "2011-11-02 16:00", 1.69, 12345.0, "France"),
        ("500010", "85123a", "WHITE HANGING HEART", 2, "2011-05-01 12:00", 2.55, 13085.0, "United Kingdom"),  # lower case
    ]
    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price",
                                     "Customer ID", "Country"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    for c in ["Invoice", "StockCode", "Description", "Country"]:
        df[c] = df[c].astype("string")
    return df


@pytest.fixture(scope="session")
def warehouse(tmp_path_factory):
    d = tmp_path_factory.mktemp("wh")
    result = clean(make_raw())
    report = load(result, path=d / "test.duckdb", report_path=d / "report.json")
    return {"path": d / "test.duckdb", "report": report, "result": result}
