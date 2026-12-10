"""The three read-only tools the agent can use. The same functions are served over MCP (mcp_server.py).

  list_tables()          -> the tables/views and what each one means
  describe_table(name)   -> columns, types and a few example rows
  run_sql(sql)           -> runs a guarded SELECT and returns rows (max 200)
"""
from dataclasses import dataclass, field

import duckdb
import pandas as pd

from analyst import config
from analyst.agent.sql_guard import ALLOWED_TABLES, UnsafeSQL, check
from analyst.config import MAX_ROWS

TABLE_NOTES = {
    "sales": "One row per product line sold (1.0M rows). Easiest table for questions. "
             "Columns: invoice_no, invoice_ts, date, year, quarter, month, month_name, year_month ('2011-03'), "
             "day_name, is_weekend, stock_code, product, customer_id (NULL = guest checkout), country, "
             "quantity, unit_price (GBP), revenue (GBP = quantity * unit_price).",
    "returns": "One row per returned product line (cancelled invoices). Columns: invoice_no, invoice_ts, date, year, "
               "month, year_month, stock_code, product, customer_id, country, quantity_returned, unit_price, refund (GBP).",
    "dim_customer": "One row per known customer: customer_id, home_country, first_purchase, last_purchase, "
                    "lifetime_orders, lifetime_revenue.",
    "dim_product": "One row per product: stock_code, description, typical_unit_price, first_sold, last_sold.",
    "dim_date": "Calendar: date, year, quarter, month, month_name, year_month, week_of_year, day_name, is_weekend.",
    "dim_country": "country_key, country.",
    "fact_sales": "Star-schema fact table behind `sales` (keys instead of names). Prefer `sales`.",
    "fact_returns": "Star-schema fact table behind `returns`. Prefer `returns`.",
}

DATA_NOTES = """Business: a UK online gift retailer selling mostly to wholesalers. Currency GBP.
Period: 2009-12-01 to 2011-12-09 (December 2011 is only 9 days; say so if a question uses it).
An order = one invoice_no. Order value = sum(revenue) per invoice_no. Guest checkouts have customer_id NULL:
include them in revenue, exclude them from customer counts. Revenue already excludes returns; net revenue
= sales revenue - returns refund."""


def connect(path=None) -> duckdb.DuckDBPyConnection:
    """Read-only connection with file/network access switched off (guardrail layer 3)."""
    return duckdb.connect(str(path or config.WAREHOUSE), read_only=True, config={"enable_external_access": False})


@dataclass
class QueryResult:
    sql: str
    df: pd.DataFrame = field(default_factory=pd.DataFrame)
    error: str | None = None
    truncated: bool = False

    def as_text(self, max_rows: int = 30) -> str:
        if self.error:
            return f"ERROR: {self.error}"
        if self.df.empty:
            return "The query returned no rows."
        txt = self.df.head(max_rows).to_csv(index=False)
        extra = f"\n({len(self.df)} rows; showing {max_rows})" if len(self.df) > max_rows else ""
        return txt + extra + ("\n(Result was cut at the row limit.)" if self.truncated else "")


def list_tables() -> str:
    return "\n".join(f"- {t}: {TABLE_NOTES[t]}" for t in TABLE_NOTES)


def describe_table(name: str, path=None) -> str:
    name = name.strip().lower()
    if name not in ALLOWED_TABLES:
        return f"Unknown table '{name}'. Available: {', '.join(sorted(ALLOWED_TABLES))}"
    with connect(path) as con:
        cols = con.execute(f"DESCRIBE {name}").df()[["column_name", "column_type"]]
        sample = con.execute(f"SELECT * FROM {name} LIMIT 3").df()
    return (f"{name}: {TABLE_NOTES[name]}\nColumns:\n{cols.to_string(index=False)}\n"
            f"Example rows:\n{sample.to_csv(index=False)}")


def run_sql(sql: str, path=None) -> QueryResult:
    try:
        safe = check(sql)
    except UnsafeSQL as e:
        return QueryResult(sql=sql, error=f"Blocked by guardrail: {e}")
    try:
        with connect(path) as con:
            df = con.execute(safe).df()
    except duckdb.Error as e:
        return QueryResult(sql=safe, error=str(e).splitlines()[0][:400])
    return QueryResult(sql=safe, df=df, truncated=len(df) >= MAX_ROWS)
