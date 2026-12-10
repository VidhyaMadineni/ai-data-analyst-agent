"""Project paths and settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW_ZIP = DATA / "raw" / "online_retail_ii.zip"
RAW_XLSX = DATA / "raw" / "online_retail_II.xlsx"
RAW_PARQUET = DATA / "raw" / "online_retail_ii.parquet"
WAREHOUSE = DATA / "warehouse.duckdb"
QUALITY_REPORT = DATA / "quality_report.json"

DATASET_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

# The agent may read at most this many rows per query (keeps answers and memory small).
MAX_ROWS = 200
