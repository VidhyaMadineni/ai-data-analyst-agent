"""Step 1 (Extract): download the UCI Online Retail II file and save it once as Parquet.

The Excel file has two sheets (2009-2010 and 2010-2011). Reading Excel is slow (about a minute),
so we do it once and keep a Parquet copy that loads in under a second.
"""
import urllib.request
import zipfile

import pandas as pd

from analyst.config import DATASET_URL, RAW_PARQUET, RAW_XLSX, RAW_ZIP


def download() -> None:
    if RAW_XLSX.exists():
        return
    RAW_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_ZIP.exists():
        print(f"Downloading {DATASET_URL} ...")
        urllib.request.urlretrieve(DATASET_URL, RAW_ZIP)
    with zipfile.ZipFile(RAW_ZIP) as z:
        z.extractall(RAW_ZIP.parent)


def extract() -> pd.DataFrame:
    """Return the raw transactions exactly as published (both sheets stacked)."""
    if RAW_PARQUET.exists():
        return pd.read_parquet(RAW_PARQUET)
    download()
    text_cols = {"Invoice": str, "StockCode": str, "Description": str, "Country": str}
    sheets = pd.read_excel(RAW_XLSX, sheet_name=None, dtype=text_cols)
    raw = pd.concat(sheets.values(), ignore_index=True)
    # Excel stores some descriptions as numbers; keep every text column as text (missing stays missing).
    for col in text_cols:
        raw[col] = raw[col].astype("string")
    raw.to_parquet(RAW_PARQUET, index=False)
    return raw


if __name__ == "__main__":
    df = extract()
    print(df.shape)
    print(df.head())
